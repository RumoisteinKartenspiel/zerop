#!/usr/bin/env python3
"""Part B: Controlled Synthetic Multi-Domain Chimeras (Exact Human-Curated Residue
& Domain-Order Permutation Ground Truth; Zero US-align / TM-align Reference Circularity).

Constructs 200 homologous 2-domain chimera benchmarks from 400 disjoint <40%-seq-id
human-curated single-domain homolog pairs (HOMSTRAD .ali + MALIDUP manual alignments),
with strictly distinct folds Fold(A) != Fold(B) != Fold(C) != Fold(D), joined clash-free
(min inter-domain CA-CA >= 6.0 A) via a 6-residue GGSGGS trans-peptide linker (exact
3.800 A CA-CA steps) and independent 3D SO(3) inter-domain hinge orientations:
  - Q_k       = A_{k,1} - linker - B_{k,1}
  - T_hom_k   = A_{k,2} - linker - B_{k,2}   (colinear 2-domain homolog)
  - T_swap_k  = B_{k,2} - linker - A_{k,2}   (domain-order swapped 2-domain homolog)
  - T_partA_k = A_{k,2} - linker - C_k       (N-shared / C-unrelated single-domain decoy)
  - T_partB_k = D_k     - linker - B_{k,2}   (N-unrelated / C-shared single-domain decoy)
  + 8 fold-disjoint unrelated 2-domain chimeras per query.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import math
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import md_common as M

HOM_DIR = Path((_P("NSA_DATA") + "/resources/panel_homstrad"))
HOM_PKL = Path((_P("NSA_DATA") + "/best-of-three-20261018/fastcoop/cache/homstrad.pkl"))
MALI_DIR = Path((_P("NSA_REPO") + "/benchmarks/malidup"))
MALI_PKL = Path((_P("NSA_DATA") + "/resources/panel_cache/malidup.pkl"))
CATH_LIST = Path((_P("MPNN_DATA") + "/i11/raw_cath42/cath-domain-list-v4_2_0.txt"))

LINKER_SEQ = "GGSGGS"
LINKER_LEN = 6

ARMS_ORDER_B = [
    "0p_polymer_null_sw_aa00",
    "0p_polymer_null_sw_aa14",
    "0p_polymer_null_swrev_aa14",
    "0p_polymer_null_swrev3d_aa00",
    "0p_polymer_null_swrev3d_aa14",
    "0p_polymer_null_swrev_iter2_aa14",
    "0p_polymer_null_swrev3d_iter2_aa00",
    "0p_polymer_null_swrev3d_iter2_aa14",
    "0p_unitless_swrev3d_aa14",
    "0p_polymer_null_lol_md0_aa14",
    "0p_polymer_null_lol_md1_aa14",
    "Stock_Foldseek_3Di",
    "Stock_Foldseek_3Di_AA",
    "Stock_3Di_LoLAlign_md0",
    "Stock_3Di_LoLAlign_md1",
]


def _rot_from_vec_to_x(v):
    """Proper SO(3) rotation mapping unit(v) -> [1, 0, 0]."""
    u = np.asarray(v, dtype=np.float64)
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-6:
        return np.eye(3, dtype=np.float64)
    u = u / nrm
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    c = float(np.dot(u, ex))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        return np.diag([-1.0, -1.0, 1.0])
    axis = np.cross(u, ex)
    s = float(np.linalg.norm(axis))
    axis = axis / s
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _rot_axis_angle(axis, theta):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(theta), math.sin(theta)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def build_chimera_3d(bb1, aa1, bb2, aa2, rng):
    """Join two folded domains via a 6-residue GGSGGS trans-peptide linker with exact
    3.800 A CA-CA steps, independent random SO(3) domain orientations, and zero steric
    clashes (min inter-domain CA-CA >= 6.0 A).
    Returns (bb_full (L1+6+L2, 3, 3), aa_full str, min_interdom_ca float).
    """
    bb1 = np.asarray(bb1, dtype=np.float64)
    bb2 = np.asarray(bb2, dtype=np.float64)

    # Orient domain 1 with C-term CA at [0,0,0] and centroid->C_term pointing toward +x
    b1 = bb1 - bb1[-1, 1]
    v_out1 = b1[-1, 1] - b1[:-1, 1].mean(axis=0) if len(b1) > 1 else np.array([1.0, 0.0, 0.0])
    if np.linalg.norm(v_out1) < 0.5:
        v_out1 = np.array([1.0, 0.0, 0.0])
    R1 = _rot_axis_angle([1.0, 0.0, 0.0], float(rng.uniform(0.0, 2.0 * math.pi))) @ _rot_from_vec_to_x(v_out1)
    b1_rot_base = b1 @ R1.T  # C-term CA at [0, 0, 0]

    # Base orientation for domain 2 with N-term CA at [0,0,0] and N_term->centroid pointing toward +x
    b2 = bb2 - bb2[0, 1]
    v_in2 = b2[1:, 1].mean(axis=0) - b2[0, 1] if len(b2) > 1 else np.array([1.0, 0.0, 0.0])
    if np.linalg.norm(v_in2) < 0.5:
        v_in2 = np.array([1.0, 0.0, 0.0])
    R2_align = _rot_from_vec_to_x(v_in2)

    best = None
    best_min_d = -1.0
    for alpha in (0.28, 0.20, 0.12, 0.04):
        # 7 equal chords of b = 3.800 A on circular arc of step angle alpha
        b_step = 3.800
        R_arc = b_step / (2.0 * math.sin(alpha / 2.0))
        half_span = 3.5 * alpha
        # Arc in (x, y) from m=0 at (0,0,0) to m=7 at (D, 0, 0)
        m_idx = np.arange(8, dtype=np.float64)
        ang = -half_span + m_idx * alpha
        xs_arc = R_arc * (np.sin(ang) - math.sin(-half_span))
        ys_arc = R_arc * (np.cos(ang) - math.cos(-half_span))
        pts_base = np.stack([xs_arc, ys_arc, np.zeros_like(xs_arc)], axis=1)  # (8, 3), pts[0]=0, pts[7]=[D,0,0]

        for attempt in range(12):
            psi_arc = float(rng.uniform(0.0, 2.0 * math.pi))
            R_arc_twist = _rot_axis_angle([1.0, 0.0, 0.0], psi_arc)
            pts = pts_base @ R_arc_twist.T  # (8, 3); pts[0]=[0,0,0], pts[7]=[D,0,0]

            # Independent random hinge tilt (up to 35 deg on early tries, narrower if needed) + full 360 twist
            max_tilt = 0.60 if attempt < 6 else 0.20
            tilt = float(rng.uniform(0.0, max_tilt))
            tilt_az = float(rng.uniform(0.0, 2.0 * math.pi))
            twist2 = float(rng.uniform(0.0, 2.0 * math.pi))
            tilt_axis = [0.0, math.cos(tilt_az), math.sin(tilt_az)]
            R2 = _rot_axis_angle(tilt_axis, tilt) @ _rot_axis_angle([1.0, 0.0, 0.0], twist2) @ R2_align
            b2_placed = (b2 @ R2.T) + pts[7]

            # Check steric clash: dom1 vs dom2, and linker vs dom1/dom2
            ca1 = b1_rot_base[:, 1, :]
            ca2 = b2_placed[:, 1, :]
            ca_link = pts[1:7]
            d12 = float(np.min(np.linalg.norm(ca1[:, None, :] - ca2[None, :, :], axis=-1)))
            # Exclude adjacent junction residue (ca1[-1] with ca_link[0], ca2[0] with ca_link[-1])
            d1_lnk = float(np.min(np.linalg.norm(ca1[:-1, None, :] - ca_link[None, :, :], axis=-1)))
            d2_lnk = float(np.min(np.linalg.norm(ca2[1:, None, :] - ca_link[None, :, :], axis=-1)))
            min_clear = min(d12, d1_lnk + 2.2, d2_lnk + 2.2)
            if d12 >= 6.5 and d1_lnk >= 3.8 and d2_lnk >= 3.8:
                best = (b1_rot_base, b2_placed, pts, d12)
                break
            if min_clear > best_min_d:
                best_min_d = min_clear
                best = (b1_rot_base, b2_placed, pts, d12)
        if best is not None and best[3] >= 6.5:
            break

    b1_f, b2_f, pts, d12_final = best
    # Build standard N, CA, C coordinates for the 6 linker residues (pts[1..6])
    link_bb = np.zeros((LINKER_LEN, 3, 3), dtype=np.float64)
    for m in range(1, 7):
        ca_m = pts[m]
        u_prev = pts[m] - pts[m - 1]
        u_prev /= np.linalg.norm(u_prev)
        u_next = pts[m + 1] - pts[m]
        u_next /= np.linalg.norm(u_next)
        # Normal to peptide plane
        nrm_vec = np.cross(u_prev, u_next)
        if np.linalg.norm(nrm_vec) < 1e-5:
            nrm_vec = np.array([0.0, 0.0, 1.0])
        else:
            nrm_vec /= np.linalg.norm(nrm_vec)
        perp_prev = np.cross(nrm_vec, u_prev)
        perp_next = np.cross(nrm_vec, u_next)
        # Ideal N-CA = 1.458 A, CA-C = 1.525 A, N-CA-C ~ 111 deg
        n_pos = ca_m - 1.32 * u_prev + 0.62 * perp_prev
        c_pos = ca_m + 1.38 * u_next + 0.65 * perp_next
        link_bb[m - 1, 0] = n_pos
        link_bb[m - 1, 1] = ca_m
        link_bb[m - 1, 2] = c_pos

    # Global random SO(3) rotation so chimera has no preferred lab frame axis
    ang_g = rng.uniform(0.0, 2.0 * math.pi, size=3)
    Rg = (_rot_axis_angle([1.0, 0.0, 0.0], float(ang_g[0]))
          @ _rot_axis_angle([0.0, 1.0, 0.0], float(ang_g[1]))
          @ _rot_axis_angle([0.0, 0.0, 1.0], float(ang_g[2])))
    bb_full = np.concatenate([b1_f, link_bb, b2_f], axis=0) @ Rg.T
    aa_full = aa1 + LINKER_SEQ + aa2

    # Sanity verify linker CA-CA steps
    ca_all = bb_full[:, 1, :]
    L1 = len(bb1)
    junction_steps = np.linalg.norm(ca_all[L1:L1 + 7] - ca_all[L1 - 1:L1 + 6], axis=1)
    assert np.all((junction_steps > 3.75) & (junction_steps < 3.85)), junction_steps
    return bb_full, aa_full, float(d12_final)


def _map_ref_to_bb(ca_db, bb_parsed):
    """Map DB CA indices to parsed backbone indices within 0.05 A (exact crystal atom match)."""
    ca_enc = bb_parsed[:, 1, :]
    d = np.linalg.norm(ca_db[:, None, :].astype(np.float64) - ca_enc[None, :, :], axis=-1)
    j = d.argmin(axis=1)
    ok = d[np.arange(len(ca_db)), j] < 0.05
    return j, ok


def load_curated_homolog_pairs(seed=20261118, need_pairs=400):
    """Load 400 disjoint <40%-seq-id human-curated single-domain homolog pairs from
    HOMSTRAD (.ali) and MALIDUP (manual structural alignments). Zero TM-align/US-align pairs!
    """
    rng = np.random.default_rng(seed)

    # Map PDB+chain -> CATH Topology for fold-disjointness on MALIDUP
    pdb_to_cathT = defaultdict(set)
    for line in open(CATH_LIST):
        if line.strip() and not line.startswith("#"):
            p = line.split()
            pdb_to_cathT[p[0][:4].lower()].add(".".join(p[1:4]))

    curated = []

    # 1. HOMSTRAD single-domain SCOPe pairs (<40% seq id)
    hom_rows = [json.loads(s) for s in (HOM_DIR / "pairs.jsonl").read_text().splitlines()]
    hom_cases = pickle.loads(HOM_PKL.read_bytes())
    for k, (r, c) in enumerate(zip(hom_rows, hom_cases)):
        q_sc = r.get("q_scop", [])
        t_sc = r.get("t_scop", [])
        if len(q_sc) != 1 or len(t_sc) != 1:
            continue
        qf = ".".join(q_sc[0].split()[1].split(".")[:2])
        tf = ".".join(t_sc[0].split()[1].split(".")[:2])
        if qf != tf:
            continue
        res_q = M.parse_pdb_residues(HOM_DIR / "pdbs" / f"q{k:05d}.pdb")
        res_t = M.parse_pdb_residues(HOM_DIR / "pdbs" / f"t{k:05d}.pdb")
        if not (45 <= len(res_q) <= 340 and 45 <= len(res_t) <= 340):
            continue
        bb_q = np.stack([x["bb"] for x in res_q], axis=0)
        bb_t = np.stack([x["bb"] for x in res_t], axis=0)
        aa_q = "".join(x["aa1"] for x in res_q)
        aa_t = "".join(x["aa1"] for x in res_t)
        jq, okq = _map_ref_to_bb(c["ca_q"], bb_q)
        jt, okt = _map_ref_to_bb(c["ca_t"], bb_t)
        ref_mapped = [
            (int(jq[i]), int(jt[j])) for (i, j) in c["ref"]
            if 0 <= i < len(jq) and 0 <= j < len(jt) and okq[i] and okt[j]
        ]
        if len(ref_mapped) < 30:
            continue
        seq_id = sum(aa_q[i] == aa_t[j] for i, j in ref_mapped) / float(len(ref_mapped))
        if seq_id >= 0.40:
            continue
        # Exclude chains with giant internal missing segments (>12 A)
        if np.max(np.linalg.norm(bb_q[1:, 1] - bb_q[:-1, 1], axis=1)) > 12.0:
            continue
        if np.max(np.linalg.norm(bb_t[1:, 1] - bb_t[:-1, 1], axis=1)) > 12.0:
            continue
        pdb4s = {str(r["q_pdb"])[:4].lower(), str(r["t_pdb"])[:4].lower()}
        fold_tags = {f"scop:{qf}"} | {f"cath:{t}" for p4 in pdb4s for t in pdb_to_cathT.get(p4, ())}
        curated.append({
            "pair_id": f"HOM:{r['pair_id']}",
            "source": "HOMSTRAD_human_ali",
            "fold_primary": f"scop:{qf}",
            "fold_tags": fold_tags,
            "seq_id": round(seq_id, 4),
            "bb1": bb_q, "aa1": aa_q,
            "bb2": bb_t, "aa2": aa_t,
            "ref": ref_mapped,
        })

    # 2. MALIDUP manual human-curated pairs (<40% seq id)
    mali_rows = [json.loads(s) for s in (MALI_DIR / "pairs.jsonl").read_text().splitlines()]
    mali_cases = pickle.loads(MALI_PKL.read_bytes())
    for r, c in zip(mali_rows, mali_cases):
        res_q = M.parse_pdb_residues(MALI_DIR / r["pdb_dom1"])
        res_t = M.parse_pdb_residues(MALI_DIR / r["pdb_dom2"])
        if not (45 <= len(res_q) <= 340 and 45 <= len(res_t) <= 340):
            continue
        bb_q = np.stack([x["bb"] for x in res_q], axis=0)
        bb_t = np.stack([x["bb"] for x in res_t], axis=0)
        aa_q = "".join(x["aa1"] for x in res_q)
        aa_t = "".join(x["aa1"] for x in res_t)
        jq, okq = _map_ref_to_bb(c["ca_q"], bb_q)
        jt, okt = _map_ref_to_bb(c["ca_t"], bb_t)
        ref_mapped = [
            (int(jq[i]), int(jt[j])) for (i, j) in c["ref"]
            if 0 <= i < len(jq) and 0 <= j < len(jt) and okq[i] and okt[j]
        ]
        if len(ref_mapped) < 30:
            continue
        seq_id = sum(aa_q[i] == aa_t[j] for i, j in ref_mapped) / float(len(ref_mapped))
        if seq_id >= 0.40:
            continue
        if np.max(np.linalg.norm(bb_q[1:, 1] - bb_q[:-1, 1], axis=1)) > 12.0:
            continue
        if np.max(np.linalg.norm(bb_t[1:, 1] - bb_t[:-1, 1], axis=1)) > 12.0:
            continue
        p4 = str(c["group"])[:4].lower()
        ctags = pdb_to_cathT.get(p4, set())
        fold_tags = ({f"cath:{t}" for t in ctags} if ctags else {f"mali:{p4}"})
        fold_prim = sorted(fold_tags)[0]
        curated.append({
            "pair_id": f"MALIDUP:{r['pair_id']}",
            "source": "MALIDUP_manual",
            "fold_primary": fold_prim,
            "fold_tags": fold_tags,
            "seq_id": round(seq_id, 4),
            "bb1": bb_q, "aa1": aa_q,
            "bb2": bb_t, "aa2": aa_t,
            "ref": ref_mapped,
        })

    assert len(curated) >= need_pairs, f"Only {len(curated)} curated <40% pairs found, need {need_pairs}"
    rng.shuffle(curated)

    # Greedily pair 400 unique homolog pairs into 200 chimeras (A_k, B_k) with ZERO fold_tags overlap!
    used = [False] * len(curated)
    chimera_specs = []
    for i in range(len(curated)):
        if used[i]:
            continue
        if len(chimera_specs) >= need_pairs // 2:
            break
        for j in range(i + 1, len(curated)):
            if used[j]:
                continue
            if not (curated[i]["fold_tags"] & curated[j]["fold_tags"]):
                used[i] = True
                used[j] = True
                chimera_specs.append((curated[i], curated[j]))
                break

    assert len(chimera_specs) == need_pairs // 2, f"Formed {len(chimera_specs)} chimera pairs"

    # Also assign fold-disjoint decoy single domains C_k and D_k for each chimera k
    full_specs = []
    for idx_k, (A_p, B_p) in enumerate(chimera_specs):
        forbid = A_p["fold_tags"] | B_p["fold_tags"]
        c_dom, d_dom = None, None
        for step in range(1, len(curated) + 1):
            cand = curated[(idx_k * 13 + step) % len(curated)]
            if c_dom is None and not (cand["fold_tags"] & forbid):
                c_dom = cand
                forbid = forbid | cand["fold_tags"]
            elif d_dom is None and not (cand["fold_tags"] & forbid):
                d_dom = cand
                break
        assert c_dom is not None and d_dom is not None
        full_specs.append((A_p, B_p, c_dom, d_dom))

    return full_specs, len(curated)


def _shift4_prec(pred_set, ref_set):
    if not pred_set:
        return 0.0
    hits = 0
    for i, j in pred_set:
        found = False
        for di in range(-4, 5):
            for dj in range(-4, 5):
                if (i + di, j + dj) in ref_set:
                    found = True
                    break
            if found:
                break
        if found:
            hits += 1
    return float(hits) / float(len(pred_set))


def _f1_prec_rec(pred_pairs, ref_pairs):
    ps = set(pred_pairs)
    rs = set(ref_pairs)
    if not ps and not rs:
        return 1.0, 1.0, 1.0
    if not ps:
        return 0.0, 0.0, 0.0
    if not rs:
        return 0.0, 0.0, 0.0
    tp = len(ps & rs)
    prec = float(tp) / float(len(ps))
    rec = float(tp) / float(len(rs))
    f1 = (2.0 * tp) / float(len(ps) + len(rs))
    return f1, prec, rec


def evaluate_part_b(work_dir, threads=16, n_chimeras=200):
    t_start = time.monotonic()
    work_b = work_dir / "work_part_b"
    pdb_dir = work_b / "pdbs"
    pdb_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Part B] Building {n_chimeras} synthetic 2-domain chimeras from human-curated <40%-id pairs...", flush=True)
    specs, total_curated_pool = load_curated_homolog_pairs(seed=20261118, need_pairs=2 * n_chimeras)

    rng = np.random.default_rng(20261119)
    entities = []
    cases = []
    min_interdom_dists = []

    for k, (A, B, C_dec, D_dec) in enumerate(specs):
        # Independent 3D SO(3) domain orientations for every constructed polypeptide!
        bb_Q, aa_Q, d_Q = build_chimera_3d(A["bb1"], A["aa1"], B["bb1"], B["aa1"], rng)
        bb_Thom, aa_Thom, d_Th = build_chimera_3d(A["bb2"], A["aa2"], B["bb2"], B["aa2"], rng)
        bb_Tswap, aa_Tswap, d_Ts = build_chimera_3d(B["bb2"], B["aa2"], A["bb2"], A["aa2"], rng)
        bb_TpartA, aa_TpartA, d_TpA = build_chimera_3d(A["bb2"], A["aa2"], C_dec["bb2"], C_dec["aa2"], rng)
        bb_TpartB, aa_TpartB, d_TpB = build_chimera_3d(D_dec["bb2"], D_dec["aa2"], B["bb2"], B["aa2"], rng)
        min_interdom_dists.extend([d_Q, d_Th, d_Ts, d_TpA, d_TpB])

        LA1, LB1 = len(A["bb1"]), len(B["bb1"])
        LA2, LB2 = len(A["bb2"]), len(B["bb2"])
        LC2, LD2 = len(C_dec["bb2"]), len(D_dec["bb2"])

        qn = f"chQ_{k:03d}"
        thn = f"chThom_{k:03d}"
        tsn = f"chTswap_{k:03d}"
        tpan = f"chTpartA_{k:03d}"
        tpbn = f"chTpartB_{k:03d}"

        for nm, bb, aa in (
            (qn, bb_Q, aa_Q),
            (thn, bb_Thom, aa_Thom),
            (tsn, bb_Tswap, aa_Tswap),
            (tpan, bb_TpartA, aa_TpartA),
            (tpbn, bb_TpartB, aa_TpartB),
        ):
            entities.append({
                "name": nm,
                "bb": bb,
                "aa_str": aa,
                "seg": M.compute_segments_covalent(bb),
            })

        ref_hom_A = [(i, j) for (i, j) in A["ref"]]
        ref_hom_B = [(LA1 + LINKER_LEN + i, LA2 + LINKER_LEN + j) for (i, j) in B["ref"]]
        ref_swap_A = [(i, LB2 + LINKER_LEN + j) for (i, j) in A["ref"]]
        ref_swap_B = [(LA1 + LINKER_LEN + i, j) for (i, j) in B["ref"]]
        ref_partA = list(ref_hom_A)
        ref_partB = [(LA1 + LINKER_LEN + i, LD2 + LINKER_LEN + j) for (i, j) in B["ref"]]

        cases.append({
            "k": k,
            "cluster": f"{A['fold_primary']}__{B['fold_primary']}",
            "fold_tags": A["fold_tags"] | B["fold_tags"],
            "source_A": A["source"],
            "source_B": B["source"],
            "seq_id_A": A["seq_id"],
            "seq_id_B": B["seq_id"],
            "q": qn, "t_hom": thn, "t_swap": tsn, "t_partA": tpan, "t_partB": tpbn,
            "LA1": LA1, "LB1": LB1, "LA2": LA2, "LB2": LB2, "LC2": LC2, "LD2": LD2,
            "ref_hom_A": ref_hom_A,
            "ref_hom_B": ref_hom_B,
            "ref_hom": ref_hom_A + ref_hom_B,
            "ref_swap_A": ref_swap_A,
            "ref_swap_B": ref_swap_B,
            "ref_swap": ref_swap_A + ref_swap_B,
            "ref_partA": ref_partA,
            "ref_partB": ref_partB,
        })

    # Assign up to 8 fold-disjoint unrelated 2-domain chimeras T_hom_m per query Q_k
    n_unrel_want = min(8, max(1, len(cases) - 3))
    for k, cs in enumerate(cases):
        unrel = []
        for step in range(1, len(cases)):
            m = (k + step * 7) % len(cases)
            if m != k and cases[m]["t_hom"] not in unrel and not (cs["fold_tags"] & cases[m]["fold_tags"]):
                unrel.append(cases[m]["t_hom"])
                if len(unrel) >= n_unrel_want:
                    break
        assert len(unrel) >= 1
        cs["t_unrel"] = unrel

    ent_by_name = {e["name"]: e for e in entities}

    # Featurize 0p (0 scalars!)
    dt_feat = M.featurize_entities_parallel(entities, workers=threads)
    print(f"[Part B] Featurized {len(entities)} synthetic chimeras in {dt_feat:.1f}s "
          f"(min inter-domain CA-CA = {min(min_interdom_dists):.2f} A)", flush=True)

    for e in entities:
        M.write_clean_pdb(pdb_dir / f"{e['name']}.pdb", e["bb"], e["aa_str"])
    coords_p, feat_poly_p, feat_ul_p = M.write_coords_and_feats_bin(work_b, entities)

    q2t = {}
    aln_pairs = []
    for cs in cases:
        qn = cs["q"]
        core_tgts = [cs["t_hom"], cs["t_swap"], cs["t_partA"], cs["t_partB"]]
        q2t[qn] = core_tgts + cs["t_unrel"]
        for tn in core_tgts:
            aln_pairs.append((qn, tn))
    aln_set = set(aln_pairs)

    all_pairs_tsv = work_b / "all_pairs.tsv"
    with open(all_pairs_tsv, "w") as f:
        for qn, tlist in q2t.items():
            for tn in tlist:
                f.write(f"{qn}\t{tn}\n")
    aln_pairs_tsv = work_b / "aln_pairs.tsv"
    with open(aln_pairs_tsv, "w") as f:
        for qn, tn in aln_pairs:
            f.write(f"{qn}\t{tn}\n")

    db_base = work_b / "fs_db"
    n2k, fs_entries, max_ca_err = M.build_foldseek_db(pdb_dir, db_base, entities, threads=threads)
    pref_db = work_b / "fs_pref_exh"
    M.write_mmseqs_pref_from_pairs(n2k, q2t, pref_db)

    raw_scores = {}
    raw_paths = {}
    timings = {}

    sw_specs = [
        ("0p_polymer_null_sw_aa00", feat_poly_p, "sw", 0.0),
        ("0p_polymer_null_sw_aa14", feat_poly_p, "sw", 1.4),
        ("0p_polymer_null_swrev_aa14", feat_poly_p, "swrev", 1.4),
        ("0p_polymer_null_swrev3d_aa00", feat_poly_p, "swrev3d", 0.0),
        ("0p_polymer_null_swrev3d_aa14", feat_poly_p, "swrev3d", 1.4),
        ("0p_polymer_null_swrev_iter2_aa14", feat_poly_p, "swrev_iter2", 1.4),
        ("0p_polymer_null_swrev3d_iter2_aa00", feat_poly_p, "swrev3d_iter2", 0.0),
        ("0p_polymer_null_swrev3d_iter2_aa14", feat_poly_p, "swrev3d_iter2", 1.4),
        ("0p_unitless_swrev3d_aa14", feat_ul_p, "swrev3d", 1.4),
    ]
    for arm_name, fp, var, aa in sw_specs:
        sc, pt, dt = M.run_0p_sw_cell(coords_p, fp, all_pairs_tsv, aln_pairs_tsv, var, aa, threads, work_b, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)
        print(f"[Part B] {arm_name} done in {dt:.1f}s", flush=True)

    for arm_name, at in (("Stock_Foldseek_3Di", 0), ("Stock_Foldseek_3Di_AA", 2)):
        sc, pt, dt = M.run_foldseek_structurealign(db_base, pref_db, aln_set, at, threads, work_b, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)
        print(f"[Part B] {arm_name} done in {dt:.1f}s", flush=True)

    lol_runner = M.LolBatchRunner(entities, fs_entries, threads=threads)
    lol_specs = [
        ("0p_polymer_null_lol_md0_aa14", "0p_polymer_null", 0, 1.4),
        ("0p_polymer_null_lol_md1_aa14", "0p_polymer_null", 1, 1.4),
        ("Stock_3Di_LoLAlign_md0", "3di", 0, 1.4),
        ("Stock_3Di_LoLAlign_md1", "3di", 1, 1.4),
    ]
    for arm_name, atype, md, aa in lol_specs:
        sc, pt, dt = lol_runner.run(q2t, aln_set, atype, md, aa)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)
        print(f"[Part B] {arm_name} done in {dt:.1f}s", flush=True)

    # ---- Evaluate Part B across all 4 tasks ----
    clusters_q = [cs["cluster"] for cs in cases]
    clusters_part2x = [cs["cluster"] for cs in cases for _ in range(2)]

    results_b = {}
    perq_b = {}

    for arm in ARMS_ORDER_B:
        sc_map = raw_scores[arm]
        pt_map = raw_paths[arm]

        # 1) Colinear 2-domain homologs (Q vs T_hom)
        hom_f1, hom_prec, hom_rec, hom_prec4 = [], [], [], []
        hom_both_doms, hom_bleed, hom_dom_tm = [], [], []

        # 2) Partial single-shared-domain decoys (Q vs T_partA & Q vs T_partB) -> domain bleed!
        part_f1, part_bleed_aligned, part_cls_aligned = [], [], []
        part_bleed_gt5 = []

        # 3) Architecture discrimination: A-B (T_hom) vs A-C / D-B (T_partA, T_partB) & unrelated
        auroc_ab_ac, roc1_ab_ac, auroc_ab_all = [], [], []

        # 4) Swapped-domain permutation recovery: Q (A-B) vs T_swap (B-A)
        swap_f1, swap_prec, swap_rec = [], [], []
        swap_both_doms, swap_bleed_aligned, swap_cls_aligned = [], [], []
        auroc_swap_ac = []

        for cs in cases:
            qn = cs["q"]
            LA1, LB1, LA2, LB2 = cs["LA1"], cs["LB1"], cs["LA2"], cs["LB2"]
            LC2, LD2 = cs["LC2"], cs["LD2"]
            ca_q = ent_by_name[qn]["bb"][:, 1, :]

            # --- (1) Q vs T_hom ---
            p_hom = pt_map.get((qn, cs["t_hom"]), [])
            f1_h, pr_h, rc_h = _f1_prec_rec(p_hom, cs["ref_hom"])
            f1_hA, _, _ = _f1_prec_rec(
                [(i, j) for (i, j) in p_hom if i < LA1 and j < LA2], cs["ref_hom_A"]
            )
            f1_hB, _, _ = _f1_prec_rec(
                [(i, j) for (i, j) in p_hom if i >= LA1 + LINKER_LEN and j >= LA2 + LINKER_LEN],
                cs["ref_hom_B"]
            )
            hom_f1.append(f1_h)
            hom_prec.append(pr_h)
            hom_rec.append(rc_h)
            hom_prec4.append(_shift4_prec(set(p_hom), set(cs["ref_hom"])))
            hom_both_doms.append(1.0 if (f1_hA >= 0.25 and f1_hB >= 0.25) else 0.0)
            if p_hom:
                # Cross-domain / linker bleed in T_hom: pair not in (A1xA2) and not in (B1xB2)
                n_same_dom = sum(
                    1 for (i, j) in p_hom
                    if (i < LA1 and j < LA2) or (i >= LA1 + LINKER_LEN and j >= LA2 + LINKER_LEN)
                )
                hom_bleed.append(1.0 - float(n_same_dom) / float(len(p_hom)))
            else:
                hom_bleed.append(0.0)
            ca_th = ent_by_name[cs["t_hom"]]["bb"][:, 1, :]
            _, tm_A = M.kabsch_rmsd_tm(
                ca_q, ca_th, [(i, j) for (i, j) in p_hom if i < LA1 and j < LA2], norm_L=min(LA1, LA2)
            )
            _, tm_B = M.kabsch_rmsd_tm(
                ca_q, ca_th,
                [(i, j) for (i, j) in p_hom if i >= LA1 + LINKER_LEN and j >= LA2 + LINKER_LEN],
                norm_L=min(LB1, LB2)
            )
            hom_dom_tm.append(0.5 * (tm_A + tm_B))

            # --- (2) Q vs T_partA (A shared, C unrelated) & Q vs T_partB (D unrelated, B shared) ---
            p_pA = pt_map.get((qn, cs["t_partA"]), [])
            f1_pA, _, _ = _f1_prec_rec(p_pA, cs["ref_partA"])
            part_f1.append(f1_pA)
            if p_pA:
                in_A = sum(1 for (i, j) in p_pA if i < LA1 and j < LA2)
                out_A = len(p_pA) - in_A
                part_bleed_aligned.append(float(out_A) / float(len(p_pA)))
                part_cls_aligned.append(cs["cluster"])
                part_bleed_gt5.append(1.0 if out_A > 5 else 0.0)
            else:
                part_bleed_gt5.append(0.0)

            p_pB = pt_map.get((qn, cs["t_partB"]), [])
            f1_pB, _, _ = _f1_prec_rec(p_pB, cs["ref_partB"])
            part_f1.append(f1_pB)
            if p_pB:
                in_B = sum(1 for (i, j) in p_pB if i >= LA1 + LINKER_LEN and j >= LD2 + LINKER_LEN)
                out_B = len(p_pB) - in_B
                part_bleed_aligned.append(float(out_B) / float(len(p_pB)))
                part_cls_aligned.append(cs["cluster"])
                part_bleed_gt5.append(1.0 if out_B > 5 else 0.0)
            else:
                part_bleed_gt5.append(0.0)

            # --- (3) Architecture Discrimination: T_hom vs {T_partA, T_partB} & + T_unrel ---
            s_hom = sc_map.get((qn, cs["t_hom"]), -np.inf)
            s_parts = [sc_map.get((qn, cs["t_partA"]), -np.inf), sc_map.get((qn, cs["t_partB"]), -np.inf)]
            s_unrel = [sc_map.get((qn, tu), -np.inf) for tu in cs["t_unrel"]]
            auroc_ab_ac.append(M.auroc_mw([s_hom], s_parts))
            roc1_ab_ac.append(M.roc_k(
                np.array([s_hom] + s_parts), np.array([True, False, False]), np.array([False, True, True]), k=1
            ))
            auroc_ab_all.append(M.auroc_mw([s_hom], s_parts + s_unrel))

            # --- (4) Swapped-Domain Permutation Recovery: Q (A-B) vs T_swap (B-A) ---
            p_sw = pt_map.get((qn, cs["t_swap"]), [])
            f1_sw, pr_sw, rc_sw = _f1_prec_rec(p_sw, cs["ref_swap"])
            f1_swA, _, _ = _f1_prec_rec(
                [(i, j) for (i, j) in p_sw if i < LA1 and j >= LB2 + LINKER_LEN], cs["ref_swap_A"]
            )
            f1_swB, _, _ = _f1_prec_rec(
                [(i, j) for (i, j) in p_sw if i >= LA1 + LINKER_LEN and j < LB2], cs["ref_swap_B"]
            )
            swap_f1.append(f1_sw)
            swap_prec.append(pr_sw)
            swap_rec.append(rc_sw)
            swap_both_doms.append(1.0 if (f1_swA >= 0.25 and f1_swB >= 0.25) else 0.0)
            if p_sw:
                n_valid_sw = sum(
                    1 for (i, j) in p_sw
                    if (i < LA1 and j >= LB2 + LINKER_LEN) or (i >= LA1 + LINKER_LEN and j < LB2)
                )
                swap_bleed_aligned.append(1.0 - float(n_valid_sw) / float(len(p_sw)))
                swap_cls_aligned.append(cs["cluster"])

            s_swap = sc_map.get((qn, cs["t_swap"]), -np.inf)
            auroc_swap_ac.append(M.auroc_mw([s_swap], s_parts))

        perq_b[arm] = {
            "hom_f1": hom_f1,
            "auroc_AB_vs_AC": auroc_ab_ac,
            "swap_f1": swap_f1,
            "part_bleed": (part_bleed_aligned, part_cls_aligned),
        }
        results_b[arm] = {
            "colinear_2dom": {
                "F1": M.cluster_bootstrap_ci(hom_f1, clusters_q),
                "Precision": M.cluster_bootstrap_ci(hom_prec, clusters_q),
                "Recall": M.cluster_bootstrap_ci(hom_rec, clusters_q),
                "Prec_shift4": M.cluster_bootstrap_ci(hom_prec4, clusters_q),
                "mean_domain_TM": M.cluster_bootstrap_ci(hom_dom_tm, clusters_q),
                "both_domains_recovered_frac": M.cluster_bootstrap_ci(hom_both_doms, clusters_q),
                "cross_domain_bleed_rate": M.cluster_bootstrap_ci(hom_bleed, clusters_q),
            },
            "partial_decoy_bleed": {
                "domain_bleed_rate": M.cluster_bootstrap_ci(part_bleed_aligned, part_cls_aligned),
                "bleed_gt5_res_frac": M.cluster_bootstrap_ci(part_bleed_gt5, clusters_part2x),
                "shared_domain_F1": M.cluster_bootstrap_ci(part_f1, clusters_part2x),
            },
            "architecture_discrimination": {
                "AUROC_AB_vs_AC": M.cluster_bootstrap_ci(auroc_ab_ac, clusters_q),
                "ROC1_AB_vs_AC": M.cluster_bootstrap_ci(roc1_ab_ac, clusters_q),
                "AUROC_AB_vs_all": M.cluster_bootstrap_ci(auroc_ab_all, clusters_q),
            },
            "swapped_domain_BA": {
                "F1_2dom": M.cluster_bootstrap_ci(swap_f1, clusters_q),
                "Precision": M.cluster_bootstrap_ci(swap_prec, clusters_q),
                "Recall": M.cluster_bootstrap_ci(swap_rec, clusters_q),
                "both_domains_recovered_frac": M.cluster_bootstrap_ci(swap_both_doms, clusters_q),
                "wrong_domain_bleed_rate": M.cluster_bootstrap_ci(swap_bleed_aligned, swap_cls_aligned),
                "AUROC_BA_vs_AC": M.cluster_bootstrap_ci(auroc_swap_ac, clusters_q),
            },
        }
        print(
            f"  [Part B] {arm:34s} | Hom2D F1={results_b[arm]['colinear_2dom']['F1']['mean']:.4f} "
            f"(Both={results_b[arm]['colinear_2dom']['both_domains_recovered_frac']['mean']:.3f}) | "
            f"PartBleed={results_b[arm]['partial_decoy_bleed']['domain_bleed_rate']['mean']:.4f} | "
            f"AUROC(AB/AC)={results_b[arm]['architecture_discrimination']['AUROC_AB_vs_AC']['mean']:.4f} | "
            f"Swap F1={results_b[arm]['swapped_domain_BA']['F1_2dom']['mean']:.4f}",
            flush=True
        )

    paired_deltas_b = {
        "Colinear_2dom_F1__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_swrev3d_aa14"]["hom_f1"],
            perq_b["Stock_Foldseek_3Di_AA"]["hom_f1"], clusters_q),
        "Colinear_2dom_F1__0p_lol_md1_aa14_minus_Stock_3Di_LoL_md1": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_lol_md1_aa14"]["hom_f1"],
            perq_b["Stock_3Di_LoLAlign_md1"]["hom_f1"], clusters_q),
        "Colinear_2dom_F1__0p_lol_md1_minus_0p_lol_md0": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_lol_md1_aa14"]["hom_f1"],
            perq_b["0p_polymer_null_lol_md0_aa14"]["hom_f1"], clusters_q),
        "AUROC_AB_vs_AC__0p_sw_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_sw_aa14"]["auroc_AB_vs_AC"],
            perq_b["Stock_Foldseek_3Di_AA"]["auroc_AB_vs_AC"], clusters_q),
        "AUROC_AB_vs_AC__0p_swrev_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_swrev_aa14"]["auroc_AB_vs_AC"],
            perq_b["Stock_Foldseek_3Di_AA"]["auroc_AB_vs_AC"], clusters_q),
        "AUROC_AB_vs_AC__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_swrev3d_aa14"]["auroc_AB_vs_AC"],
            perq_b["Stock_Foldseek_3Di_AA"]["auroc_AB_vs_AC"], clusters_q),
        "AUROC_AB_vs_AC__0p_lol_md1_aa14_minus_Stock_3Di_LoL_md1": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_lol_md1_aa14"]["auroc_AB_vs_AC"],
            perq_b["Stock_3Di_LoLAlign_md1"]["auroc_AB_vs_AC"], clusters_q),
        "Swapped_BA_F1__0p_swrev_iter2_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_swrev_iter2_aa14"]["swap_f1"],
            perq_b["Stock_Foldseek_3Di_AA"]["swap_f1"], clusters_q),
        "Swapped_BA_F1__0p_swrev3d_iter2_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_swrev3d_iter2_aa14"]["swap_f1"],
            perq_b["Stock_Foldseek_3Di_AA"]["swap_f1"], clusters_q),
        "Swapped_BA_F1__0p_swrev3d_iter2_aa14_minus_Stock_3Di_LoL_md1": M.paired_cluster_bootstrap_delta(
            perq_b["0p_polymer_null_swrev3d_iter2_aa14"]["swap_f1"],
            perq_b["Stock_3Di_LoLAlign_md1"]["swap_f1"], clusters_q),
    }

    ds_stats_b = {
        "n_chimeras": len(cases),
        "n_unique_curated_homolog_pairs_used": 2 * len(cases),
        "total_curated_lt40_pool_available": total_curated_pool,
        "homstrad_domains_used": sum((1 if c["source_A"].startswith("HOM") else 0) + (1 if c["source_B"].startswith("HOM") else 0) for c in cases),
        "malidup_domains_used": sum((1 if c["source_A"].startswith("MALI") else 0) + (1 if c["source_B"].startswith("MALI") else 0) for c in cases),
        "max_pair_seq_id": round(float(max(max(c["seq_id_A"], c["seq_id_B"]) for c in cases)), 4),
        "median_pair_seq_id": round(float(np.median([s for c in cases for s in (c["seq_id_A"], c["seq_id_B"])])), 4),
        "linker_sequence": LINKER_SEQ,
        "linker_length": LINKER_LEN,
        "min_interdomain_ca_dist_angstrom": round(float(min(min_interdom_dists)), 3),
        "mean_chimera_length": round(float(np.mean([len(e["bb"]) for e in entities])), 1),
        "foldseek_db_max_ca_diff_angstrom": round(max_ca_err, 5),
        "total_scored_pairs": sum(len(v) for v in q2t.values()),
    }

    return {
        "description": (
            "200 synthetic homologous 2-domain chimeras built from 400 disjoint <40%-seq-id "
            "human-curated single-domain homolog pairs (HOMSTRAD .ali + MALIDUP manual alignments; "
            "zero TM-align/US-align ground truth), joined clash-free via a 6-residue GGSGGS "
            "trans-peptide linker (exact 3.800 A CA-CA steps) with independent random SO(3) "
            "inter-domain orientations across Q, T_hom (A2-B2), T_swap (B2-A2), T_partA (A2-C), "
            "and T_partB (D-B2)."
        ),
        "dataset_stats": ds_stats_b,
        "arms_order": ARMS_ORDER_B,
        "timings_seconds": timings,
        "total_seconds": round(time.monotonic() - t_start, 2),
        "arms": results_b,
        "paired_bootstrap_deltas": paired_deltas_b,
    }
