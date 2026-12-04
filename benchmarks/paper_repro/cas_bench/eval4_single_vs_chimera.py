#!/usr/bin/env python3
"""Evaluation 4: Individual Single-Domain vs. 2-Domain Chimera F1 Check.

Evaluates the exact 400 unique <40% seq-id human-curated domain pairs (229 HOMSTRAD + 171 MALIDUP)
used to build the 200 synthetic 2-domain chimeras in multidomain_bench/part_b_chimeras.py,
scoring them as individual single-domain pairs under strict zero-parameter rules:
  - csls = 0.0 everywhere
  - 0 neural weights
  - 0 fitted dataset scalars (vc_clean55_polymer_null & vc_clean55_unitless)

Directly compares single-domain F1 (overall n=400, HOMSTRAD n=229, MALIDUP n=171) against
colinear 2-domain chimera F1 and swapped B-A 2-domain chimera F1 from multidomain_benchmark.json.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import os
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

import md_common as M          # noqa: E402
import part_b_chimeras as PB   # noqa: E402


def run_eval4(threads=16):
    t0 = time.monotonic()
    M.verify_binaries()
    work_dir = CAS_DIR / "work_eval4_single_dom"
    pdb_dir = work_dir / "pdbs"
    q_pdb_dir = work_dir / "q_pdbs"
    t_pdb_dir = work_dir / "t_pdbs"
    for d in (work_dir, pdb_dir, q_pdb_dir, t_pdb_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load the exact 200 chimera specs -> 400 unique curated single-domain pairs (A_k, B_k)
    specs, total_pool = PB.load_curated_homolog_pairs(seed=20261118, need_pairs=400)
    dom_pairs = []
    for k, (A_p, B_p, _C_dec, _D_dec) in enumerate(specs):
        dom_pairs.append((k, "A", A_p))
        dom_pairs.append((k, "B", B_p))
    assert len(dom_pairs) == 400

    entities = []
    q2t = {}
    aln_pairs = []
    for idx, (k, slot, dp) in enumerate(dom_pairs):
        qn = f"sdQ_{idx:03d}"
        tn = f"sdT_{idx:03d}"
        entities.append({
            "name": qn,
            "bb": dp["bb1"],
            "aa_str": dp["aa1"],
            "seg": M.compute_segments_covalent(dp["bb1"]),
        })
        entities.append({
            "name": tn,
            "bb": dp["bb2"],
            "aa_str": dp["aa2"],
            "seg": M.compute_segments_covalent(dp["bb2"]),
        })
        q2t[qn] = [tn]
        aln_pairs.append((qn, tn))

    aln_set = set(aln_pairs)
    ent_by_name = {e["name"]: e for e in entities}

    dt_feat = M.featurize_entities_parallel(entities, workers=threads)
    print(f"[Eval 4] Featurized {len(entities)} single domains (400 pairs) in {dt_feat:.2f}s", flush=True)

    for e in entities:
        p = pdb_dir / f"{e['name']}.pdb"
        M.write_clean_pdb(p, e["bb"], e["aa_str"])
        sub_p = (q_pdb_dir if e["name"].startswith("sdQ_") else t_pdb_dir) / f"{e['name']}.pdb"
        if not sub_p.exists():
            sub_p.symlink_to(p)

    coords_p, feat_poly_p, feat_ul_p = M.write_coords_and_feats_bin(work_dir, entities)
    pairs_tsv = work_dir / "pairs_400.tsv"
    with open(pairs_tsv, "w") as f:
        for qn, tn in aln_pairs:
            f.write(f"{qn}\t{tn}\n")

    db_base = work_dir / "fs_db"
    n2k, fs_entries, max_ca_err = M.build_foldseek_db(pdb_dir, db_base, entities, threads=threads)
    pref_db = work_dir / "fs_pref_exh"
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
        sc, pt, dt = M.run_0p_sw_cell(coords_p, fp, pairs_tsv, pairs_tsv, var, aa, threads, work_dir, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    for arm_name, at in (("Stock_Foldseek_3Di", 0), ("Stock_Foldseek_3Di_AA", 2)):
        sc, pt, dt = M.run_foldseek_structurealign(db_base, pref_db, aln_set, at, threads, work_dir, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    sc_fsp, pt_fsp, dt_fsp = M.run_foldseek_default_fspref(q_pdb_dir, t_pdb_dir, aln_set, threads, work_dir, "fspref_einf")
    raw_scores["Stock_Foldseek_fspref_3Di_AA_einf"] = sc_fsp
    raw_paths["Stock_Foldseek_fspref_3Di_AA_einf"] = pt_fsp
    timings["Stock_Foldseek_fspref_3Di_AA_einf"] = round(dt_fsp, 3)

    lol_runner = M.LolBatchRunner(entities, fs_entries, threads=threads)
    lol_specs = [
        ("0p_polymer_null_lol_md0_aa00", "0p_polymer_null", 0, 0.0),
        ("0p_polymer_null_lol_md0_aa14", "0p_polymer_null", 0, 1.4),
        ("0p_polymer_null_lol_md1_aa00", "0p_polymer_null", 1, 0.0),
        ("0p_polymer_null_lol_md1_aa14", "0p_polymer_null", 1, 1.4),
        ("Stock_3Di_LoLAlign_md0", "3di", 0, 1.4),
        ("Stock_3Di_LoLAlign_md1", "3di", 1, 1.4),
    ]
    for arm_name, atype, md, aa in lol_specs:
        sc, pt, dt = lol_runner.run(q2t, aln_set, atype, md, aa)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 3)

    arms_order = [x[0] for x in sw_specs] + [
        "0p_polymer_null_lol_md0_aa00",
        "0p_polymer_null_lol_md0_aa14",
        "0p_polymer_null_lol_md1_aa00",
        "0p_polymer_null_lol_md1_aa14",
        "Stock_Foldseek_3Di",
        "Stock_Foldseek_3Di_AA",
        "Stock_Foldseek_fspref_3Di_AA_einf",
        "Stock_3Di_LoLAlign_md0",
        "Stock_3Di_LoLAlign_md1",
    ]

    # Load 2-domain chimera results for exact side-by-side comparison
    md_json = json.loads((PANEL_ROOT / "results" / "multidomain_benchmark.json").read_text())
    part_b_arms = md_json["part_b_synthetic_chimeras"]["arms"]

    clusters_all = [dp["fold_primary"] for _, _, dp in dom_pairs]
    hom_idx = [i for i, (_, _, dp) in enumerate(dom_pairs) if dp["source"].startswith("HOM")]
    mali_idx = [i for i, (_, _, dp) in enumerate(dom_pairs) if dp["source"].startswith("MALI")]
    assert len(hom_idx) == 229 and len(mali_idx) == 171

    # Chimera-level clusters (200 chimeras, pairing domain 2*k and 2*k+1)
    chim_clusters = [f"{specs[k][0]['fold_primary']}__{specs[k][1]['fold_primary']}" for k in range(200)]

    per_arm = {}
    f1_vecs = {}
    for arm in arms_order:
        pt_map = raw_paths[arm]
        f1s, precs, recs, prec4s, tms, n_aligned = [], [], [], [], [], []
        # Also compute exact pooled 2-domain F1 if both single domains were aligned independently without a chimera!
        ideal_pooled_2dom_f1 = []
        for idx, (k, slot, dp) in enumerate(dom_pairs):
            qn, tn = f"sdQ_{idx:03d}", f"sdT_{idx:03d}"
            pred = pt_map.get((qn, tn), [])
            f1, pr, rc = PB._f1_prec_rec(pred, dp["ref"])
            p4 = PB._shift4_prec(set(pred), set(dp["ref"]))
            ca_q = ent_by_name[qn]["bb"][:, 1, :]
            ca_t = ent_by_name[tn]["bb"][:, 1, :]
            _, tm = M.kabsch_rmsd_tm(ca_q, ca_t, pred, norm_L=min(len(ca_q), len(ca_t)))
            f1s.append(f1)
            precs.append(pr)
            recs.append(rc)
            prec4s.append(p4)
            tms.append(tm)
            n_aligned.append(1.0 if len(pred) > 0 else 0.0)

        for k in range(200):
            pA = set(pt_map.get((f"sdQ_{2*k:03d}", f"sdT_{2*k:03d}"), []))
            pB = set(pt_map.get((f"sdQ_{2*k+1:03d}", f"sdT_{2*k+1:03d}"), []))
            rA = set(dom_pairs[2*k][2]["ref"])
            rB = set(dom_pairs[2*k+1][2]["ref"])
            tp_tot = len(pA & rA) + len(pB & rB)
            den_tot = len(pA) + len(pB) + len(rA) + len(rB)
            ideal_pooled_2dom_f1.append((2.0 * tp_tot / den_tot) if den_tot > 0 else 0.0)

        f1_vecs[arm] = f1s
        f1_hom = [f1s[i] for i in hom_idx]
        cls_hom = [clusters_all[i] for i in hom_idx]
        f1_mali = [f1s[i] for i in mali_idx]
        cls_mali = [clusters_all[i] for i in mali_idx]

        pb_entry = part_b_arms.get(arm)
        if pb_entry is None and arm == "Stock_Foldseek_fspref_3Di_AA_einf":
            pb_entry = part_b_arms.get("Default_Foldseek_fspref_3Di_AA")
        chim_colinear_f1 = pb_entry["colinear_2dom"]["F1"] if pb_entry else None
        chim_swap_f1 = pb_entry["swapped_domain_BA"]["F1_2dom"] if pb_entry else None
        chim_both_frac = pb_entry["colinear_2dom"]["both_domains_recovered_frac"]["mean"] if pb_entry else None
        chim_swap_both = pb_entry["swapped_domain_BA"]["both_domains_recovered_frac"]["mean"] if pb_entry else None

        s1_mean = float(np.mean(f1s))
        ideal2_ci = M.cluster_bootstrap_ci(ideal_pooled_2dom_f1, chim_clusters)
        drop_vs_single = round(chim_colinear_f1["mean"] - s1_mean, 4) if chim_colinear_f1 else None
        drop_vs_pooled_single = round(chim_colinear_f1["mean"] - ideal2_ci["mean"], 4) if chim_colinear_f1 else None

        per_arm[arm] = {
            "single_domain_all_400": {
                "F1": M.cluster_bootstrap_ci(f1s, clusters_all),
                "Precision": M.cluster_bootstrap_ci(precs, clusters_all),
                "Recall": M.cluster_bootstrap_ci(recs, clusters_all),
                "Prec_shift4": M.cluster_bootstrap_ci(prec4s, clusters_all),
                "TM": M.cluster_bootstrap_ci(tms, clusters_all),
                "pair_hit_rate": round(float(np.mean(n_aligned)), 4),
            },
            "single_domain_HOMSTRAD_229": {
                "F1": M.cluster_bootstrap_ci(f1_hom, cls_hom),
                "TM": M.cluster_bootstrap_ci([tms[i] for i in hom_idx], cls_hom),
            },
            "single_domain_MALIDUP_171": {
                "F1": M.cluster_bootstrap_ci(f1_mali, cls_mali),
                "TM": M.cluster_bootstrap_ci([tms[i] for i in mali_idx], cls_mali),
            },
            "pooled_independent_single_domain_2dom_equivalent": ideal2_ci,
            "stitched_2dom_chimera_colinear_F1": chim_colinear_f1,
            "stitched_2dom_chimera_both_domains_hit": chim_both_frac,
            "stitched_2dom_chimera_swapped_BA_F1": chim_swap_f1,
            "stitched_2dom_chimera_swapped_both_hit": chim_swap_both,
            "delta_colinear_2dom_minus_single_dom_mean_F1": drop_vs_single,
            "delta_colinear_2dom_minus_pooled_single_F1": drop_vs_pooled_single,
        }
        c2_str = f"{chim_colinear_f1['mean']:.4f}" if chim_colinear_f1 else "  n/a "
        sw_str = f"{chim_swap_f1['mean']:.4f}" if chim_swap_f1 else "  n/a "
        dr_str = f"{drop_vs_single:+.4f}" if drop_vs_single is not None else "  n/a "
        print(
            f"  [Eval 4] {arm:34s} | 1-Dom F1={s1_mean:.4f} "
            f"(HOM={np.mean(f1_hom):.4f}, MALI={np.mean(f1_mali):.4f}) | "
            f"2-Dom Colinear={c2_str} (Δ={dr_str}) | Swap B-A={sw_str}",
            flush=True
        )

    paired_deltas = {
        "SingleDom_400_F1__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            f1_vecs["0p_polymer_null_swrev3d_aa14"], f1_vecs["Stock_Foldseek_3Di_AA"], clusters_all),
        "SingleDom_HOM229_F1__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            [f1_vecs["0p_polymer_null_swrev3d_aa14"][i] for i in hom_idx],
            [f1_vecs["Stock_Foldseek_3Di_AA"][i] for i in hom_idx],
            [clusters_all[i] for i in hom_idx]),
        "SingleDom_MALI171_F1__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            [f1_vecs["0p_polymer_null_swrev3d_aa14"][i] for i in mali_idx],
            [f1_vecs["Stock_Foldseek_3Di_AA"][i] for i in mali_idx],
            [clusters_all[i] for i in mali_idx]),
        "SingleDom_400_F1__0p_lol_md0_aa14_minus_Stock_3Di_LoL_md0": M.paired_cluster_bootstrap_delta(
            f1_vecs["0p_polymer_null_lol_md0_aa14"], f1_vecs["Stock_3Di_LoLAlign_md0"], clusters_all),
        "SingleDom_400_F1__0p_lol_md1_aa14_minus_Stock_3Di_LoL_md1": M.paired_cluster_bootstrap_delta(
            f1_vecs["0p_polymer_null_lol_md1_aa14"], f1_vecs["Stock_3Di_LoLAlign_md1"], clusters_all),
        "SingleDom_400_F1__Stock_Foldseek_3Di_AA_minus_Stock_Foldseek_fspref_einf": M.paired_cluster_bootstrap_delta(
            f1_vecs["Stock_Foldseek_3Di_AA"], f1_vecs["Stock_Foldseek_fspref_3Di_AA_einf"], clusters_all),
    }

    out = {
        "evaluation": "eval4_single_domain_vs_2domain_chimera_f1",
        "csls": 0.0,
        "neural_weights": 0,
        "fitted_dataset_scalars": 0,
        "n_unique_single_domain_pairs": 400,
        "n_homstrad_pairs": 229,
        "n_malidup_pairs": 171,
        "n_stitched_chimeras": 200,
        "foldseek_db_max_ca_diff_angstrom": round(max_ca_err, 5),
        "timings_seconds": timings,
        "total_seconds": round(time.monotonic() - t0, 2),
        "arms_order": arms_order,
        "arms": per_arm,
        "paired_bootstrap_deltas": paired_deltas,
    }
    receipt_p = CAS_DIR / "receipt_eval4_single_vs_chimera.json"
    receipt_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Eval 4] Saved {receipt_p} in {out['total_seconds']:.2f}s", flush=True)
    return out


if __name__ == "__main__":
    run_eval4(threads=16)
