#!/usr/bin/env python3
"""Part A: Real Multi-Domain PDB Chains with Human-Curated CATH v4.2 S40 Domain Boundaries.

Reconstructs native experimental multi-domain crystal chains directly from original PDB
coordinates of consecutive CATH S40 domains (1abcA01 + 1abcA02 + ... in native crystal
residue order), verified 100% domain-complete against cath-domain-list-v4_2_0.txt,
strictly pdb4-disjoint, all domains within each chain having distinct CATH Topologies
(T_i != T_j), and covalently intact peptide junctions (2.5 A <= CA-CA <= 4.5 A).

Evaluates (csls = 0.0 everywhere):
  - Task A1: Single-domain S40 queries (<40% seq id, pdb4-disjoint) vs full multi-domain
             crystal chains (retrieval ROC5/ROC1 at H & T, domain localization precision,
             domain-bleed error into adjacent non-homologous domains, Kabsch TM-score).
  - Task A2: Multi-domain architecture discrimination (A-B true full-architecture homologs
             vs A-C / D-B single-shared-domain promiscuity decoys & C-D unrelated chains).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import md_common as M

CATH_LIST = Path((_P("MPNN_DATA") + "/i11/raw_cath42/cath-domain-list-v4_2_0.txt"))
DOMPDB_DIR = Path((_P("MPNN_DATA") + "/i11/dompdb"))

ARMS_ORDER_A = [
    "0p_polymer_null_sw_aa00",
    "0p_polymer_null_sw_aa14",
    "0p_polymer_null_swrev_aa14",
    "0p_polymer_null_swrev3d_aa00",
    "0p_polymer_null_swrev3d_aa14",
    "0p_polymer_null_swrev3d_iter2_aa14",
    "0p_unitless_swrev3d_aa14",
    "0p_polymer_null_lol_md0_aa14",
    "0p_polymer_null_lol_md1_aa14",
    "Stock_Foldseek_3Di",
    "Stock_Foldseek_3Di_AA",
    "Stock_Foldseek_fspref_3Di_AA_einf",
    "Stock_3Di_LoLAlign_md0",
    "Stock_3Di_LoLAlign_md1",
]


def build_part_a_dataset(seed=20261118, target_gallery=260, target_q_single=100):
    rng = np.random.default_rng(seed)
    all_cath_by_chain = defaultdict(list)
    cath_labels = {}
    for line in open(CATH_LIST):
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        dom = p[0]
        all_cath_by_chain[dom[:5]].append(dom)
        # (T, H, S35)
        cath_labels[dom] = (".".join(p[1:4]), ".".join(p[1:5]), ".".join(p[1:6]))

    s40_doms = set(os.listdir(DOMPDB_DIR))

    # 1. Reconstruct all complete, pdb4-unique, covalently-intact 2-4 domain chains with all-distinct T
    pool_md = []
    seen_pdb4 = set()
    for ch, doms in sorted(all_cath_by_chain.items()):
        pdb4 = ch[:4]
        if pdb4 in seen_pdb4:
            continue
        if not (2 <= len(doms) <= 4):
            continue
        if not all(d in s40_doms for d in doms):
            continue
        Ts_raw = [cath_labels[d][0] for d in doms]
        if len(set(Ts_raw)) != len(doms):
            continue
        all_res = []
        ok = True
        for d in sorted(doms):
            res_d = M.parse_pdb_residues(DOMPDB_DIR / d)
            if len(res_d) < 35:
                ok = False
                break
            for r in res_d:
                all_res.append((r["key"], d, r["aa1"], r["bb"]))
        if not ok:
            continue
        rks = [x[0] for x in all_res]
        if len(set(rks)) != len(rks):
            continue
        all_res.sort(key=lambda x: x[0])
        L_tot = len(all_res)
        if L_tot > 1100:
            continue
        # Verify each domain is a single contiguous block in native sequence order
        blocks = []
        cur_start = 0
        for idx, (_, d, _, _) in enumerate(all_res):
            if not blocks or blocks[-1]["dom"] != d:
                if blocks:
                    blocks[-1]["end"] = idx - 1
                blocks.append({"dom": d, "start": idx, "end": idx})
            else:
                blocks[-1]["end"] = idx
        if len(blocks) != len(doms):
            continue
        bb = np.stack([x[3] for x in all_res], axis=0)
        ca = bb[:, 1, :]
        dists = np.linalg.norm(ca[1:] - ca[:-1], axis=1)
        b_jumps = [dists[b["end"]] for b in blocks[:-1]]
        if not all(2.4 <= dj <= 4.5 for dj in b_jumps):
            continue
        ordered_doms = [b["dom"] for b in blocks]
        arch_T = tuple(cath_labels[d][0] for d in ordered_doms)
        arch_H = tuple(cath_labels[d][1] for d in ordered_doms)
        for b in blocks:
            b["T"] = cath_labels[b["dom"]][0]
            b["H"] = cath_labels[b["dom"]][1]
            b["length"] = b["end"] - b["start"] + 1
        aa_str = "".join(x[2] for x in all_res)
        seg = M.compute_segments_covalent(bb, [x[0] for x in all_res])
        seen_pdb4.add(pdb4)
        pool_md.append({
            "name": f"md_{ch}",
            "chain_id": ch,
            "pdb4": pdb4,
            "n_dom": len(blocks),
            "blocks": blocks,
            "arch_T": arch_T,
            "arch_H": arch_H,
            "set_T": frozenset(arch_T),
            "set_H": frozenset(arch_H),
            "bb": bb,
            "aa_str": aa_str,
            "seg": seg,
            "max_boundary_ca_dist": round(float(max(b_jumps)), 3),
        })

    # Stratified deterministic selection of gallery (target_gallery = 260):
    # Prioritize conserved H-architectures (>=2 members) that also share >=1 H domain with
    # other distinct T-architectures so Task A2 has rich full-homolog + partial-decoy pairs,
    # plus 3-domain and 4-domain multi-domain chains!
    by_arch_H = defaultdict(list)
    H_to_archT = defaultdict(set)
    for item in pool_md:
        by_arch_H[item["arch_H"]].append(item)
        for h in item["set_H"]:
            H_to_archT[h].add(item["arch_T"])

    conserved_archs = [
        ah for ah, lst in sorted(by_arch_H.items())
        if len(lst) >= 2 and any(len(H_to_archT[h]) >= 2 for h in ah)
    ]
    rng.shuffle(conserved_archs)

    selected = []
    sel_names = set()
    # 1) Take up to 4 chains per conserved H-architecture (~160 chains)
    for ah in conserved_archs:
        if len(selected) >= 165:
            break
        lst = list(by_arch_H[ah])
        rng.shuffle(lst)
        for it in lst[:4]:
            selected.append(it)
            sel_names.add(it["name"])

    # 2) Add partial-decoy partner chains (sharing >=1 H with already-selected conserved chains, diff arch_T)
    sel_Hs = set(h for it in selected for h in it["set_H"])
    sel_archTs = Counter(it["arch_T"] for it in selected)
    partial_cands = [
        it for it in pool_md
        if it["name"] not in sel_names and (it["set_H"] & sel_Hs) and len(by_arch_H[it["arch_H"]]) == 1
    ]
    rng.shuffle(partial_cands)
    for it in partial_cands[:45]:
        selected.append(it)
        sel_names.add(it["name"])

    # 3) Ensure strong 3-domain and 4-domain representation
    for nd, quota in ((4, 10), (3, 35)):
        cands_nd = [it for it in pool_md if it["name"] not in sel_names and it["n_dom"] == nd]
        rng.shuffle(cands_nd)
        for it in cands_nd[:quota]:
            if len(selected) < target_gallery:
                selected.append(it)
                sel_names.add(it["name"])

    # 4) Fill remaining up to target_gallery
    rem = [it for it in pool_md if it["name"] not in sel_names]
    rng.shuffle(rem)
    for it in rem:
        if len(selected) >= target_gallery:
            break
        selected.append(it)
        sel_names.add(it["name"])

    gallery = sorted(selected, key=lambda x: x["name"])
    used_pdb4 = set(it["pdb4"] for it in gallery)

    # Build Task A1 single-domain queries: strictly single-domain crystal chains ('00'),
    # pdb4-disjoint from all gallery chains and from each other, matching H in gallery!
    gal_H_counts = Counter(h for it in gallery for h in it["set_H"])
    single_by_H = defaultdict(list)
    seen_q_pdb4 = set(used_pdb4)
    for d in sorted(s40_doms):
        if not d.endswith("00"):
            continue
        ch = d[:5]
        pdb4 = d[:4]
        if pdb4 in seen_q_pdb4 or len(all_cath_by_chain[ch]) != 1:
            continue
        t_lab, h_lab, _ = cath_labels[d]
        if gal_H_counts[h_lab] < 1:
            continue
        res_d = M.parse_pdb_residues(DOMPDB_DIR / d)
        if not (50 <= len(res_d) <= 280):
            continue
        bb = np.stack([r["bb"] for r in res_d], axis=0)
        ca = bb[:, 1, :]
        # Check clean crystal chain without huge gaps
        if len(ca) > 1 and np.max(np.linalg.norm(ca[1:] - ca[:-1], axis=1)) > 12.0:
            continue
        seen_q_pdb4.add(pdb4)
        single_by_H[h_lab].append({
            "name": f"sd_{d}",
            "dom_id": d,
            "pdb4": pdb4,
            "T": t_lab,
            "H": h_lab,
            "bb": bb,
            "aa_str": "".join(r["aa1"] for r in res_d),
            "seg": M.compute_segments_covalent(bb, [r["key"] for r in res_d]),
        })

    h_keys = sorted(single_by_H.keys())
    rng.shuffle(h_keys)
    queries_a1 = []
    # Round-robin across distinct H superfamilies for maximum fold/superfamily diversity
    for pass_num in range(3):
        for hk in h_keys:
            if len(queries_a1) >= target_q_single:
                break
            if len(single_by_H[hk]) > pass_num:
                queries_a1.append(single_by_H[hk][pass_num])
        if len(queries_a1) >= target_q_single:
            break
    queries_a1.sort(key=lambda x: x["name"])

    # Identify Task A2 multi-domain queries: gallery chains having >=1 non-self full arch_H homolog
    # AND >=1 partial single-shared-domain decoy (shares >=1 H, different arch_T) in gallery!
    queries_a2 = []
    for q in gallery:
        n_full = sum(1 for t in gallery if t["name"] != q["name"] and t["arch_H"] == q["arch_H"])
        n_part = sum(
            1 for t in gallery
            if t["name"] != q["name"] and t["arch_T"] != q["arch_T"] and bool(t["set_H"] & q["set_H"])
        )
        if n_full >= 1 and n_part >= 1:
            queries_a2.append(q["name"])

    stats = {
        "n_pool_complete_intact_md": len(pool_md),
        "n_gallery_md": len(gallery),
        "gallery_n_dom_counts": {str(k): int(v) for k, v in sorted(Counter(x["n_dom"] for x in gallery).items())},
        "gallery_mean_length": round(float(np.mean([len(x["bb"]) for x in gallery])), 1),
        "n_queries_task_a1": len(queries_a1),
        "task_a1_distinct_H": len(set(q["H"] for q in queries_a1)),
        "task_a1_distinct_T": len(set(q["T"] for q in queries_a1)),
        "n_queries_task_a2": len(queries_a2),
        "pdb4_overlap_q_vs_gallery": len(set(q["pdb4"] for q in queries_a1) & set(g["pdb4"] for g in gallery)),
    }
    assert stats["pdb4_overlap_q_vs_gallery"] == 0
    return gallery, queries_a1, queries_a2, stats


def evaluate_part_a(work_dir, threads=16):
    t_start = time.monotonic()
    work_a = work_dir / "work_part_a"
    work_a.mkdir(parents=True, exist_ok=True)
    pdb_all_dir = work_a / "pdbs_all"
    pdb_q1_dir = work_a / "pdbs_q1"
    pdb_gal_dir = work_a / "pdbs_gal"
    for d in (pdb_all_dir, pdb_q1_dir, pdb_gal_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[Part A] Building human-curated CATH v4.2 S40 multi-domain dataset...", flush=True)
    gallery, queries_a1, queries_a2_names, ds_stats = build_part_a_dataset()
    print(f"[Part A] Dataset stats: {ds_stats}", flush=True)

    entities = queries_a1 + gallery
    ent_by_name = {e["name"]: e for e in entities}
    gal_by_name = {g["name"]: g for g in gallery}
    gal_names = [g["name"] for g in gallery]

    # Featurize 0p (0 scalars!)
    dt_feat = M.featurize_entities_parallel(entities, workers=threads)
    print(f"[Part A] Featurized {len(entities)} chains (0p polymer_null & unitless) in {dt_feat:.1f}s", flush=True)

    # Write clean PDBs + 0p binary files
    for q in queries_a1:
        p = pdb_all_dir / f"{q['name']}.pdb"
        M.write_clean_pdb(p, q["bb"], q["aa_str"])
        M.write_clean_pdb(pdb_q1_dir / f"{q['name']}.pdb", q["bb"], q["aa_str"])
    for g in gallery:
        p = pdb_all_dir / f"{g['name']}.pdb"
        M.write_clean_pdb(p, g["bb"], g["aa_str"])
        M.write_clean_pdb(pdb_gal_dir / f"{g['name']}.pdb", g["bb"], g["aa_str"])

    coords_p, feat_poly_p, feat_ul_p = M.write_coords_and_feats_bin(work_a, entities)

    # Candidate pairs: Task A1 (q_single x gallery) + Task A2 (q_md x non-self gallery)
    q2t_all = {}
    for q in queries_a1:
        q2t_all[q["name"]] = list(gal_names)
    for qn in queries_a2_names:
        q2t_all[qn] = [gn for gn in gal_names if gn != qn]

    # Homologous pairs in Task A1 where we evaluate boundary localization & TM-score
    hom_pairs_a1 = []
    for q in queries_a1:
        for g in gallery:
            if q["H"] in g["set_H"]:
                hom_pairs_a1.append((q["name"], g["name"]))
    hom_set_a1 = set(hom_pairs_a1)
    print(f"[Part A] Total scored pairs: {sum(len(v) for v in q2t_all.values())}, "
          f"Task A1 H-homolog pairs for localization: {len(hom_pairs_a1)}", flush=True)

    all_pairs_tsv = work_a / "all_pairs.tsv"
    with open(all_pairs_tsv, "w") as f:
        for qn, tlist in q2t_all.items():
            for tn in tlist:
                f.write(f"{qn}\t{tn}\n")
    aln_pairs_tsv = work_a / "aln_pairs_a1.tsv"
    with open(aln_pairs_tsv, "w") as f:
        for qn, tn in hom_pairs_a1:
            f.write(f"{qn}\t{tn}\n")

    # Build Foldseek DB & verify 1-to-1 residue & CA parity
    db_base = work_a / "fs_db"
    n2k, fs_entries, max_ca_err = M.build_foldseek_db(pdb_all_dir, db_base, entities, threads=threads)
    ds_stats["foldseek_db_max_ca_diff_angstrom"] = round(max_ca_err, 5)
    pref_db = work_a / "fs_pref_exh"
    M.write_mmseqs_pref_from_pairs(n2k, q2t_all, pref_db)

    raw_scores = {}
    raw_paths = {}
    timings = {}

    # 1. 0p Gotoh SW arms (csls = 0.0)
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
        sc, pt, dt = M.run_0p_sw_cell(coords_p, fp, all_pairs_tsv, aln_pairs_tsv, var, aa, threads, work_a, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)
        print(f"[Part A] {arm_name} done in {dt:.1f}s", flush=True)

    # 2. Stock Foldseek exhaustive Stage-2 (3Di & 3Di+AA) + Default Foldseek (fspref + 3Di+AA)
    for arm_name, at in (("Stock_Foldseek_3Di", 0), ("Stock_Foldseek_3Di_AA", 2)):
        sc, pt, dt = M.run_foldseek_structurealign(db_base, pref_db, hom_set_a1, at, threads, work_a, arm_name)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)
        print(f"[Part A] {arm_name} done in {dt:.1f}s", flush=True)

    # Stock Foldseek with native fspref (-e inf) on A1 (q1 vs gal) and A2 (gal vs gal)
    sc_def1, pt_def1, dt_def1 = M.run_foldseek_default_fspref(pdb_q1_dir, pdb_gal_dir, hom_set_a1, threads, work_a, "a1")
    sc_def2, _, dt_def2 = M.run_foldseek_default_fspref(pdb_gal_dir, pdb_gal_dir, set(), threads, work_a, "a2")
    sc_def = dict(sc_def1)
    for (qn, tn), v in sc_def2.items():
        if qn != tn:
            sc_def[(qn, tn)] = v
    raw_scores["Stock_Foldseek_fspref_3Di_AA_einf"] = sc_def
    raw_paths["Stock_Foldseek_fspref_3Di_AA_einf"] = pt_def1
    timings["Stock_Foldseek_fspref_3Di_AA_einf"] = round(dt_def1 + dt_def2, 2)
    print(f"[Part A] Stock_Foldseek_fspref_3Di_AA_einf done in {dt_def1 + dt_def2:.1f}s", flush=True)

    # 3. 0p + Stock LoLAlign (md0 & md1, aa=1.4) and Stock 3Di + LoLAlign (md0 & md1, aa=1.4)
    lol_runner = M.LolBatchRunner(entities, fs_entries, threads=threads)
    lol_specs = [
        ("0p_polymer_null_lol_md0_aa14", "0p_polymer_null", 0, 1.4),
        ("0p_polymer_null_lol_md1_aa14", "0p_polymer_null", 1, 1.4),
        ("Stock_3Di_LoLAlign_md0", "3di", 0, 1.4),
        ("Stock_3Di_LoLAlign_md1", "3di", 1, 1.4),
    ]
    for arm_name, atype, md, aa in lol_specs:
        sc, pt, dt = lol_runner.run(q2t_all, hom_set_a1, atype, md, aa)
        raw_scores[arm_name] = sc
        raw_paths[arm_name] = pt
        timings[arm_name] = round(dt, 2)
        print(f"[Part A] {arm_name} done in {dt:.1f}s", flush=True)

    # ---- Evaluate Task A1 ----
    task_a1_results = {}
    perq_a1 = {}
    a1_clusters_q = [q["T"] for q in queries_a1]
    a1_clusters_hom = [ent_by_name[qn]["T"] for qn, _ in hom_pairs_a1]

    for arm in ARMS_ORDER_A:
        sc_map = raw_scores[arm]
        pt_map = raw_paths[arm]
        roc5_H, roc5_T, roc1_H, roc1_T = [], [], [], []
        for q in queries_a1:
            qn = q["name"]
            s_vec = np.array([sc_map.get((qn, gn), -np.inf) for gn in gal_names], dtype=np.float64)
            pos_H = np.array([q["H"] in gal_by_name[gn]["set_H"] for gn in gal_names], dtype=bool)
            pos_T = np.array([q["T"] in gal_by_name[gn]["set_T"] for gn in gal_names], dtype=bool)
            neg = np.array([q["T"] not in gal_by_name[gn]["set_T"] for gn in gal_names], dtype=bool)
            roc5_H.append(M.roc_k(s_vec, pos_H, neg, k=5))
            roc5_T.append(M.roc_k(s_vec, pos_T, neg, k=5))
            roc1_H.append(M.roc_k(s_vec, pos_H, neg, k=1))
            roc1_T.append(M.roc_k(s_vec, pos_T, neg, k=1))

        loc_prec_aligned, bleed_rate_aligned = [], []
        loc_prec_all, bleed_gt5, dom_cov = [], [], []
        tm_true_dom, tm_qnorm_full = [], []
        cls_aligned = []

        for (qn, gn), cl in zip(hom_pairs_a1, a1_clusters_hom):
            q = ent_by_name[qn]
            g = gal_by_name[gn]
            # Find the unique homologous domain block inside g
            blk = next(b for b in g["blocks"] if b["H"] == q["H"])
            s_dom, e_dom = blk["start"], blk["end"]
            L_dom = blk["length"]
            path = pt_map.get((qn, gn), [])
            if len(path) == 0:
                loc_prec_all.append(0.0)
                bleed_gt5.append(0.0)
                dom_cov.append(0.0)
                tm_true_dom.append(0.0)
                tm_qnorm_full.append(0.0)
                continue
            in_dom = [(i, j) for (i, j) in path if s_dom <= j <= e_dom]
            n_in = len(in_dom)
            n_out = len(path) - n_in
            p_loc = float(n_in) / float(len(path))
            loc_prec_aligned.append(p_loc)
            bleed_rate_aligned.append(1.0 - p_loc)
            cls_aligned.append(cl)

            loc_prec_all.append(p_loc)
            bleed_gt5.append(1.0 if n_out > 5 else 0.0)
            dom_cov.append(float(n_in) / float(L_dom))

            _, tm_dom = M.kabsch_rmsd_tm(q["bb"][:, 1, :], g["bb"][:, 1, :], in_dom,
                                         norm_L=min(len(q["bb"]), L_dom))
            _, tm_full = M.kabsch_rmsd_tm(q["bb"][:, 1, :], g["bb"][:, 1, :], path,
                                          norm_L=len(q["bb"]))
            tm_true_dom.append(tm_dom)
            tm_qnorm_full.append(tm_full)

        perq_a1[arm] = {
            "roc5_H": roc5_H, "roc5_T": roc5_T,
            "bleed_aligned": (bleed_rate_aligned, cls_aligned),
            "tm_true_dom": tm_true_dom,
        }
        task_a1_results[arm] = {
            "ROC5_H": M.cluster_bootstrap_ci(roc5_H, a1_clusters_q),
            "ROC5_T": M.cluster_bootstrap_ci(roc5_T, a1_clusters_q),
            "ROC1_H": M.cluster_bootstrap_ci(roc1_H, a1_clusters_q),
            "ROC1_T": M.cluster_bootstrap_ci(roc1_T, a1_clusters_q),
            "domain_loc_precision": M.cluster_bootstrap_ci(loc_prec_aligned, cls_aligned),
            "domain_bleed_rate": M.cluster_bootstrap_ci(bleed_rate_aligned, cls_aligned),
            "domain_loc_precision_uncond": M.cluster_bootstrap_ci(loc_prec_all, a1_clusters_hom),
            "bleed_gt5_res_frac": M.cluster_bootstrap_ci(bleed_gt5, a1_clusters_hom),
            "true_dom_coverage": M.cluster_bootstrap_ci(dom_cov, a1_clusters_hom),
            "TM_true_domain": M.cluster_bootstrap_ci(tm_true_dom, a1_clusters_hom),
            "TM_full_aln_query_norm": M.cluster_bootstrap_ci(tm_qnorm_full, a1_clusters_hom),
            "n_hom_pairs_total": len(hom_pairs_a1),
            "n_hom_pairs_aligned": len(loc_prec_aligned),
        }
        print(
            f"  [Task A1] {arm:32s} | ROC5 H/T = {task_a1_results[arm]['ROC5_H']['mean']:.4f} / "
            f"{task_a1_results[arm]['ROC5_T']['mean']:.4f} | "
            f"LocPrec = {task_a1_results[arm]['domain_loc_precision']['mean']:.4f} | "
            f"Bleed = {task_a1_results[arm]['domain_bleed_rate']['mean']:.4f} | "
            f"TM_dom = {task_a1_results[arm]['TM_true_domain']['mean']:.4f}",
            flush=True
        )

    # ---- Evaluate Task A2 ----
    task_a2_results = {}
    perq_a2 = {}
    a2_clusters = ["__".join(gal_by_name[qn]["arch_T"]) for qn in queries_a2_names]

    for arm in ARMS_ORDER_A:
        sc_map = raw_scores[arm]
        auroc_ab_ac, roc1_ab_ac, roc5_full_all, auroc_ab_all = [], [], [], []
        for qn in queries_a2_names:
            q = gal_by_name[qn]
            t_list = q2t_all[qn]
            s_vec = np.array([sc_map.get((qn, tn), -np.inf) for tn in t_list], dtype=np.float64)
            is_full = np.array([gal_by_name[tn]["arch_H"] == q["arch_H"] for tn in t_list], dtype=bool)
            is_part = np.array([
                gal_by_name[tn]["arch_T"] != q["arch_T"] and bool(gal_by_name[tn]["set_H"] & q["set_H"])
                for tn in t_list
            ], dtype=bool)
            is_not_full = np.array([gal_by_name[tn]["arch_T"] != q["arch_T"] for tn in t_list], dtype=bool)

            auroc_ab_ac.append(M.auroc_mw(s_vec[is_full], s_vec[is_part]))
            roc1_ab_ac.append(M.roc_k(s_vec, is_full, is_part, k=1))
            roc5_full_all.append(M.roc_k(s_vec, is_full, is_not_full, k=5))
            auroc_ab_all.append(M.auroc_mw(s_vec[is_full], s_vec[is_not_full]))

        perq_a2[arm] = {
            "auroc_AB_vs_AC": auroc_ab_ac,
            "roc5_full_arch": roc5_full_all,
        }
        task_a2_results[arm] = {
            "AUROC_AB_vs_AC": M.cluster_bootstrap_ci(auroc_ab_ac, a2_clusters),
            "ROC1_AB_vs_AC": M.cluster_bootstrap_ci(roc1_ab_ac, a2_clusters),
            "ROC5_full_arch_vs_all": M.cluster_bootstrap_ci(roc5_full_all, a2_clusters),
            "AUROC_AB_vs_all": M.cluster_bootstrap_ci(auroc_ab_all, a2_clusters),
            "n_queries": len(queries_a2_names),
        }
        print(
            f"  [Task A2] {arm:32s} | AUROC(AB vs AC) = {task_a2_results[arm]['AUROC_AB_vs_AC']['mean']:.4f} | "
            f"ROC1(AB vs AC) = {task_a2_results[arm]['ROC1_AB_vs_AC']['mean']:.4f} | "
            f"ROC5(Full Arch) = {task_a2_results[arm]['ROC5_full_arch_vs_all']['mean']:.4f}",
            flush=True
        )

    # Paired bootstrap deltas for primary 0p (swrev3d aa=1.4 & lol_md1 aa=1.4) vs Stock Foldseek 3Di+AA & Stock 3Di LoL md1
    paired_deltas_a = {
        "Task_A1_ROC5_T__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_a1["0p_polymer_null_swrev3d_aa14"]["roc5_T"],
            perq_a1["Stock_Foldseek_3Di_AA"]["roc5_T"], a1_clusters_q),
        "Task_A1_ROC5_T__0p_swrev3d_aa14_minus_Stock_Foldseek_fspref_einf": M.paired_cluster_bootstrap_delta(
            perq_a1["0p_polymer_null_swrev3d_aa14"]["roc5_T"],
            perq_a1["Stock_Foldseek_fspref_3Di_AA_einf"]["roc5_T"], a1_clusters_q),
        "Task_A1_TM_dom__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_a1["0p_polymer_null_swrev3d_aa14"]["tm_true_dom"],
            perq_a1["Stock_Foldseek_3Di_AA"]["tm_true_dom"], a1_clusters_hom),
        "Task_A2_AUROC_AB_vs_AC__0p_sw_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_a2["0p_polymer_null_sw_aa14"]["auroc_AB_vs_AC"],
            perq_a2["Stock_Foldseek_3Di_AA"]["auroc_AB_vs_AC"], a2_clusters),
        "Task_A2_AUROC_AB_vs_AC__0p_swrev_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_a2["0p_polymer_null_swrev_aa14"]["auroc_AB_vs_AC"],
            perq_a2["Stock_Foldseek_3Di_AA"]["auroc_AB_vs_AC"], a2_clusters),
        "Task_A2_AUROC_AB_vs_AC__0p_swrev3d_aa14_minus_Stock_Foldseek_3Di_AA": M.paired_cluster_bootstrap_delta(
            perq_a2["0p_polymer_null_swrev3d_aa14"]["auroc_AB_vs_AC"],
            perq_a2["Stock_Foldseek_3Di_AA"]["auroc_AB_vs_AC"], a2_clusters),
        "Task_A2_AUROC_AB_vs_AC__0p_lol_md1_aa14_minus_Stock_3Di_LoL_md1": M.paired_cluster_bootstrap_delta(
            perq_a2["0p_polymer_null_lol_md1_aa14"]["auroc_AB_vs_AC"],
            perq_a2["Stock_3Di_LoLAlign_md1"]["auroc_AB_vs_AC"], a2_clusters),
    }

    return {
        "description": (
            "Real experimental multi-domain PDB crystal chains reconstructed from human-curated "
            "CATH v4.2 S40 domains in native crystal sequence/3D coordinate order (100% domain-complete "
            "chains, <40% seq id S40 non-redundant, strictly pdb4-disjoint, all domains within each "
            "chain having distinct CATH Topologies T_i != T_j, and covalently intact crystal junctions "
            "2.5 A <= CA-CA <= 4.5 A; zero US-align/TM-align ground truth)."
        ),
        "dataset_stats": ds_stats,
        "arms_order": ARMS_ORDER_A,
        "timings_seconds": timings,
        "total_seconds": round(time.monotonic() - t_start, 2),
        "Task_A1_domain_in_multidomain": task_a1_results,
        "Task_A2_architecture_discrimination": task_a2_results,
        "paired_bootstrap_deltas": paired_deltas_a,
    }
