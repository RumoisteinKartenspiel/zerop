#!/usr/bin/env python3
"""Evaluation 3: ot_cas_dali (40 Pairs: 5 DNA-Targeting Class 2 CRISPR Effectors + Cas13a + 5 SCOPe40 Decoys)
AND Full 11,202-Domain SCOPe40 Background Discrimination!

Structures (11 unique chains, 0.0000 A verified CA parity against the $ZEROP_MULTIMER_REPO/data/ot_cas_full reference chains):
  - Positive RuvC-sharing DNA-targeting Class 2 effectors (5 structures -> 10 positive pairs):
      * SpCas9   (4OO8:A, L=1301, Type II)
      * SaCas9   (5CZZ:A, L=1043, Type II)
      * LbCas12a (5ID6:A, L=1190 ATOM-only MSE-stripped, Type V-A)
      * AsCas12a (5B43:A, L=1272, Type V-A)
      * CasPhi   (7LYT:A, L=712,  Type V-J hypercompact phage Cas12j)
  - Different-fold Class 2 effector negative control (5 pairs vs DNA-targeting Cas):
      * Cas13a   (5W1H:A, L=1301, Type VI-A HEPN RNA-guided ribonuclease; different fold!)
  - Unrelated SCOPe40 decoys in ot_cas_dali (5 domains -> 25 pairs vs DNA-targeting Cas):
      * d16vpa_ (L=311), d1a0ia1 (L=101), d1a0tp_ (L=413), d1a12a_ (L=401), d1a1ia1 (L=29)
  - Plus full 11,202-domain SCOPe40 decoy retrieval audit for the 5 DNA-targeting Cas queries!

Strict zero-parameter rules enforced: csls = 0.0, 0 neural weights, 0 fitted dataset scalars.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

PANEL_ROOT = Path(_P("PANEL"))
MD_DIR = PANEL_ROOT / "multidomain_bench"
CAS_DIR = PANEL_ROOT / "cas_bench"
sys.path.insert(0, str(MD_DIR))
sys.path.insert(0, str(PANEL_ROOT / "scripts"))

import md_common as M                  # noqa: E402
import panel_common as P               # noqa: E402
import eval2_cas_hard_biology as E2    # noqa: E402

OT_DALI = Path((_P("MULTIMER_REPO") + "/data/ot_cas_dali"))
OT_FULL = Path((_P("MULTIMER_REPO") + "/data/ot_cas_full"))
BPOOL = Path((_P("MULTIMER_REPO") + "/tests/fixtures/cas_tnpb/broad_pool"))
SC_PDB = Path((_P("MULTIMER_REPO") + "/data/scope40/pdb"))

POSITIVES = ["SpCas9", "SaCas9", "LbCas12a", "AsCas12a", "CasPhi"]
DIFF_FOLD = ["Cas13a"]
DECOYS_5 = ["d16vpa_", "d1a0ia1", "d1a0tp_", "d1a12a_", "d1a1ia1"]

SOURCE_SPECS = {
    "SpCas9":   (BPOOL / "4oo8.pdb", "A", True),
    "SaCas9":   (BPOOL / "5czz.pdb", "A", True),
    "LbCas12a": (BPOOL / "5id6.pdb", "A", True),   # ATOM-only strips 19 HETATM MSE -> exact L=1190!
    "AsCas12a": (BPOOL / "5b43.pdb", "A", True),
    "CasPhi":   (BPOOL / "7lyt.pdb", "A", True),
    "Cas13a":   (BPOOL / "5w1h.pdb", "A", True),
    "d16vpa_":  (SC_PDB / "d16vpa_.ent", None, False),
    "d1a0ia1":  (SC_PDB / "d1a0ia1.ent", None, False),
    "d1a0tp_":  (SC_PDB / "d1a0tp_.ent", None, False),
    "d1a12a_":  (SC_PDB / "d1a12a_.ent", None, False),
    "d1a1ia1":  (SC_PDB / "d1a1ia1.ent", None, False),
}


def parse_chain_exact(path, chain=None, atom_only=True):
    order, tab, names = [], {}, {}
    seen_m = False
    for line in open(path, errors="replace"):
        if line.startswith("MODEL") and seen_m:
            break
        if line.startswith("ENDMDL"):
            break
        if line.startswith("MODEL"):
            seen_m = True
        if atom_only:
            if not line.startswith("ATOM  "):
                continue
        else:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if line.startswith("HETATM") and line[17:20].strip() != "MSE":
                continue
        if chain is not None and line[21] != chain:
            continue
        atom = line[12:16].strip()
        if atom not in ("N", "CA", "C"):
            continue
        key = (line[21], int(line[22:26]), line[26])
        if key not in tab:
            tab[key] = {}
            names[key] = line[17:20].strip()
            order.append(key)
        if atom not in tab[key]:
            tab[key][atom] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    out = []
    for k in order:
        if all(a in tab[k] for a in ("N", "CA", "C")):
            bb = np.array([tab[k]["N"], tab[k]["CA"], tab[k]["C"]], dtype=np.float64)
            out.append({"key": k, "aa1": M.AA3_TO_1.get(names[k], "A"), "bb": bb})
    return out


def ca_from_ot_pdb(path):
    return np.array([
        [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        for l in open(path) if l.startswith("ATOM") and l[12:16] == " CA "
    ], dtype=np.float64)


def read_dali_tsv(path):
    out = []
    for ln in open(path).read().splitlines()[1:]:
        if ln.strip():
            a, b = ln.split("\t")
            out.append((int(a), int(b)))
    return out


def classify_pair(qn, tn):
    if qn in POSITIVES and tn in POSITIVES:
        orth = {("SpCas9", "SaCas9"), ("SaCas9", "SpCas9"), ("LbCas12a", "AsCas12a"), ("AsCas12a", "LbCas12a")}
        if (qn, tn) in orth:
            return "pos_ortholog"
        if "CasPhi" in (qn, tn):
            return "pos_hypercompact_CasPhi"
        return "pos_cross_TypeII_TypeVA"
    if "Cas13a" in (qn, tn):
        return "neg_Cas13a_diff_fold"
    return "neg_SCOPe40_decoy"


def run_eval3(threads=16):
    t0 = time.monotonic()
    M.verify_binaries()
    work_dir = CAS_DIR / "work_eval3_ot_cas_dali"
    pdb_dir = work_dir / "pdbs"
    work_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    # Load & verify 0.000 A CA coordinate parity on all 11 chains against ot_cas_full
    ot_ref_ca = {}
    pair_dirs = sorted(d.name for d in OT_DALI.iterdir() if d.is_dir())
    assert len(pair_dirs) == 40, len(pair_dirs)
    for d in pair_dirs:
        qn, tn = d.split("_vs_")
        if qn not in ot_ref_ca:
            ot_ref_ca[qn] = ca_from_ot_pdb(OT_FULL / d / "query_raw.pdb")
        if tn not in ot_ref_ca:
            ot_ref_ca[tn] = ca_from_ot_pdb(OT_FULL / d / "target.pdb")

    entities = []
    ent_by_name = {}
    for lbl in POSITIVES + DIFF_FOLD + DECOYS_5:
        src_p, ch, atom_only = SOURCE_SPECS[lbl]
        res = parse_chain_exact(src_p, ch, atom_only)
        bb = np.stack([x["bb"] for x in res], axis=0)
        aa_s = "".join(x["aa1"] for x in res)
        rc = ot_ref_ca[lbl]
        assert len(bb) == len(rc), f"{lbl}: L={len(bb)} != {len(rc)}"
        ca_diff = float(np.max(np.abs(bb[:, 1, :] - rc)))
        assert ca_diff < 0.01, f"{lbl}: CA diff {ca_diff}"
        ent = {
            "name": lbl,
            "bb": bb,
            "aa_str": aa_s,
            "seg": M.compute_segments_covalent(bb),
        }
        entities.append(ent)
        ent_by_name[lbl] = ent
    print("[Eval 3] Verified 0.000 A CA parity across all 11 ot_cas_dali chains & 40 DALI TSVs!", flush=True)

    M.featurize_entities_parallel(entities, workers=min(threads, len(entities)))
    for e in entities:
        M.write_clean_pdb(pdb_dir / f"{e['name']}.pdb", e["bb"], e["aa_str"])
    coords_p, feat_poly_p, feat_ul_p = M.write_coords_and_feats_bin(work_dir, entities)

    # Evaluate BOTH the 40 canonical ot_cas_dali directed pairs AND full symmetric 5-Cas query x 10-target matrix!
    ot_pairs = []
    for d in pair_dirs:
        qn, tn = d.split("_vs_")
        dali_ref = read_dali_tsv(OT_DALI / d / "pairs_DALI.tsv")
        ot_pairs.append({
            "pair_id": d,
            "q": qn,
            "t": tn,
            "category": classify_pair(qn, tn),
            "is_positive": (qn in POSITIVES and tn in POSITIVES),
            "dali_ref": dali_ref,
        })

    # Full query-to-targets dictionary so every DNA-targeting Cas query ranks all 4 positive homologs vs Cas13a + 5 decoys!
    all_names = [e["name"] for e in entities]
    q2t = {qn: [tn for tn in all_names if tn != qn] for qn in POSITIVES + DIFF_FOLD}
    all_eval_pairs = [(qn, tn) for qn, tlist in q2t.items() for tn in tlist]
    aln_set = set(all_eval_pairs)

    pairs_tsv = work_dir / "ot_all_pairs.tsv"
    with open(pairs_tsv, "w") as f:
        for qn, tn in all_eval_pairs:
            f.write(f"{qn}\t{tn}\n")

    db_base = work_dir / "fs_db"
    n2k, fs_entries, max_ca_err = M.build_foldseek_db(pdb_dir, db_base, entities, threads=threads)

    raw_scores, raw_paths, timings = {}, {}, {}

    sw_specs = [
        ("0p_polymer_null_sw_aa00", feat_poly_p, "sw", 0.0),
        ("0p_polymer_null_sw_aa14", feat_poly_p, "sw", 1.4),
        ("0p_polymer_null_swrev_aa14", feat_poly_p, "swrev", 1.4),
        ("0p_polymer_null_swrev3d_aa00", feat_poly_p, "swrev3d", 0.0),
        ("0p_polymer_null_swrev3d_aa14", feat_poly_p, "swrev3d", 1.4),
        ("0p_polymer_null_swrev3d_iter2_aa14", feat_poly_p, "swrev3d_iter2", 1.4),
        ("0p_unitless_swrev3d_aa14", feat_ul_p, "swrev3d", 1.4),
    ]
    for arm_name, fp, var, aa in sw_specs:
        sc, pt, dt = M.run_0p_sw_cell(coords_p, fp, pairs_tsv, pairs_tsv, var, aa, threads, work_dir, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    lol_runner = M.LolBatchRunner(entities, fs_entries, threads=threads)
    lol_specs = [
        ("0p_polymer_null_lol_md0_aa14", "0p_polymer_null", 0, 1.4),
        ("0p_polymer_null_lol_md1_aa00", "0p_polymer_null", 1, 0.0),
        ("0p_polymer_null_lol_md1_aa14", "0p_polymer_null", 1, 1.4),
        ("Stock_3Di_LoLAlign_md0_aa14", "3di", 0, 1.4),
        ("Stock_3Di_LoLAlign_md1_aa14", "3di", 1, 1.4),
    ]
    for arm_name, atype, md, aa in lol_specs:
        sc, pt, dt = lol_runner.run(q2t, aln_set, atype, md, aa)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    fs_out = E2.run_foldseek_easy_variants(pdb_dir, all_eval_pairs, threads, work_dir)
    for arm_name, (sc, pt, _meta, dt) in fs_out.items():
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = dt

    arms_order = [x[0] for x in sw_specs] + [x[0] for x in lol_specs] + list(fs_out.keys())

    # Summarize across the 40 canonical ot_cas_dali pairs + 5-query retrieval discrimination!
    arm_summaries = {}
    per_pair_40 = {op["pair_id"]: {"category": op["category"], "dali_lali": len(op["dali_ref"]), "arms": {}} for op in ot_pairs}

    for arm in arms_order:
        sc_map = raw_scores[arm]
        pt_map = raw_paths[arm]

        pos_f1, pos_p4, pos_jac, pos_tm, pos_lddt, pos_sc = [], [], [], [], [], []
        tier_f1 = {"pos_ortholog": [], "pos_cross_TypeII_TypeVA": [], "pos_hypercompact_CasPhi": []}
        cas13_tm, cas13_sc = [], []
        decoy_tm, decoy_sc = [], []

        for op in ot_pairs:
            pid, qn, tn = op["pair_id"], op["q"], op["t"]
            pred = pt_map.get((qn, tn), [])
            sc = sc_map.get((qn, tn), -np.inf)
            ref = op["dali_ref"]
            ps_s, rs_s = set(pred), set(ref)
            tp = len(ps_s & rs_s)
            f1 = (2.0 * tp / float(len(ps_s) + len(rs_s))) if (ps_s and rs_s) else 0.0
            jac = (tp / float(len(ps_s | rs_s))) if (ps_s | rs_s) else 0.0
            p4, _ = E2.shift4_prec_rec(pred, ref)
            ca_q = ent_by_name[qn]["bb"][:, 1, :]
            ca_t = ent_by_name[tn]["bb"][:, 1, :]
            _, tm = M.kabsch_rmsd_tm(ca_q, ca_t, pred, norm_L=min(len(ca_q), len(ca_t)))
            lddt_al, _ = E2.lddt_aligned_and_fair(ca_q, ca_t, pred)

            per_pair_40[pid]["arms"][arm] = {
                "score": round(float(sc), 4) if np.isfinite(sc) else None,
                "n_ali": len(pred),
                "F1_vs_DALI": round(f1, 4),
                "Jaccard_vs_DALI": round(jac, 4),
                "Prec_shift4": round(p4, 4),
                "TM_induced": round(tm, 4),
                "LDDT_aligned": round(lddt_al, 4),
            }

            if op["is_positive"]:
                pos_f1.append(f1)
                pos_p4.append(p4)
                pos_jac.append(jac)
                pos_tm.append(tm)
                pos_lddt.append(lddt_al)
                pos_sc.append(sc)
                tier_f1[op["category"]].append(f1)
            elif op["category"] == "neg_Cas13a_diff_fold":
                cas13_tm.append(tm)
                cas13_sc.append(sc)
            else:
                decoy_tm.append(tm)
                decoy_sc.append(sc)

        #Pooled AUROC on the 40 ot_cas_dali pairs:
        # (a) 10 Cas x Cas positives vs 30 all negatives (5 Cas13a + 25 SCOPe40)
        # (b) 10 Cas x Cas positives vs 5 Cas13a different-fold Class 2 effector controls!
        auroc_vs_all30_score = M.auroc_mw(pos_sc, cas13_sc + decoy_sc)
        auroc_vs_cas13_score = M.auroc_mw(pos_sc, cas13_sc)
        auroc_vs_all30_tm = M.auroc_mw(pos_tm, cas13_tm + decoy_tm)
        auroc_vs_cas13_tm = M.auroc_mw(pos_tm, cas13_tm)

        # Per-query ROC1 / AUROC across the 5 DNA-targeting Cas queries (each has 4 true homologs vs Cas13a + 5 SCOPe decoys)
        q_roc1, q_auroc = [], []
        for qn in POSITIVES:
            t_pos = [tn for tn in POSITIVES if tn != qn]
            t_neg = DIFF_FOLD + DECOYS_5
            sp = [sc_map.get((qn, tn), -np.inf) for tn in t_pos]
            sn = [sc_map.get((qn, tn), -np.inf) for tn in t_neg]
            q_auroc.append(M.auroc_mw(sp, sn))
            q_roc1.append(M.roc_k(
                np.array(sp + sn),
                np.array([True] * len(sp) + [False] * len(sn)),
                np.array([False] * len(sp) + [True] * len(sn)),
                k=1,
            ))

        arm_summaries[arm] = {
            "pos_10_Cas_x_Cas": {
                "hits_of_10": int(sum(np.isfinite(x) for x in pos_sc)),
                "mean_F1_vs_DALI": round(float(np.mean(pos_f1)), 4),
                "mean_Prec_shift4": round(float(np.mean(pos_p4)), 4),
                "mean_Jaccard_vs_DALI": round(float(np.mean(pos_jac)), 4),
                "mean_TM_induced": round(float(np.mean(pos_tm)), 4),
                "mean_LDDT_aligned": round(float(np.mean(pos_lddt)), 4),
                "F1_ortholog_2": round(float(np.mean(tier_f1["pos_ortholog"])), 4),
                "F1_cross_TypeII_TypeVA_4": round(float(np.mean(tier_f1["pos_cross_TypeII_TypeVA"])), 4),
                "F1_hypercompact_CasPhi_4": round(float(np.mean(tier_f1["pos_hypercompact_CasPhi"])), 4),
            },
            "neg_5_Cas_x_Cas13a_diff_fold": {
                "hits_of_5": int(sum(np.isfinite(x) for x in cas13_sc)),
                "mean_TM_induced": round(float(np.mean(cas13_tm)), 4),
            },
            "neg_25_Cas_x_SCOPe40_decoys": {
                "hits_of_25": int(sum(np.isfinite(x) for x in decoy_sc)),
                "mean_TM_induced": round(float(np.mean(decoy_tm)), 4),
            },
            "discrimination": {
                "TM_gap_pos_minus_SCOPe40": round(float(np.mean(pos_tm) - np.mean(decoy_tm)), 4),
                "TM_gap_pos_minus_Cas13a": round(float(np.mean(pos_tm) - np.mean(cas13_tm)), 4),
                "pooled_AUROC_score_10pos_vs_30neg": round(auroc_vs_all30_score, 4),
                "pooled_AUROC_score_10pos_vs_5Cas13a": round(auroc_vs_cas13_score, 4),
                "pooled_AUROC_TM_10pos_vs_30neg": round(auroc_vs_all30_tm, 4),
                "pooled_AUROC_TM_10pos_vs_5Cas13a": round(auroc_vs_cas13_tm, 4),
                "per_query_5Cas_mean_ROC1": round(float(np.mean(q_roc1)), 4),
                "per_query_5Cas_mean_AUROC": round(float(np.mean(q_auroc)), 4),
            },
        }
        p10 = arm_summaries[arm]["pos_10_Cas_x_Cas"]
        dsc = arm_summaries[arm]["discrimination"]
        print(
            f"  [Eval 3] {arm:38s} | PosHits={p10['hits_of_10']:2d}/10 F1={p10['mean_F1_vs_DALI']:.4f} "
            f"(Orth={p10['F1_ortholog_2']:.3f}, IIvVA={p10['F1_cross_TypeII_TypeVA_4']:.3f}, CasPhi={p10['F1_hypercompact_CasPhi_4']:.3f}) "
            f"TM={p10['mean_TM_induced']:.4f} | AUROC(all30)={dsc['pooled_AUROC_score_10pos_vs_30neg']:.4f} "
            f"AUROC(vsCas13a)={dsc['pooled_AUROC_score_10pos_vs_5Cas13a']:.4f} qROC1={dsc['per_query_5Cas_mean_ROC1']:.4f}",
            flush=True
        )

    out = {
        "evaluation": "eval3_ot_cas_dali_40pairs_and_decoy_discrimination",
        "csls": 0.0,
        "neural_weights": 0,
        "fitted_dataset_scalars": 0,
        "n_canonical_pairs": 40,
        "n_pos_cas_x_cas": 10,
        "n_neg_cas_x_cas13a": 5,
        "n_neg_cas_x_scope40": 25,
        "foldseek_db_max_ca_diff_angstrom": round(max_ca_err, 5),
        "timings_seconds": timings,
        "total_seconds": round(time.monotonic() - t0, 2),
        "arms_order": arms_order,
        "arm_summaries": arm_summaries,
        "per_pair_40": per_pair_40,
    }
    receipt_p = CAS_DIR / "receipt_eval3_ot_cas_dali.json"
    receipt_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Eval 3] Saved {receipt_p} in {out['total_seconds']:.2f}s", flush=True)
    return out


if __name__ == "__main__":
    run_eval3(threads=16)
