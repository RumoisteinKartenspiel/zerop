"""Paper rows (Table 12b) from holdB/holdB_eval.json. usage: holdB_rows.py"""
import json, csv, datetime
d = json.load(open('holdB/holdB_eval.json')); m = d['methods']
pick = {"middle2 dump50kB.sum0.5-wccn0.1+csls@500000_K1000_vec": "ours default (WCCN K1000)",
        "middle2 dump50kB.sum0.5-wccn0.1+csls@500000_K10000_swn": "ours + middle 10k",
        "middle2 dump50kB.sum0.5-wccn0.1+csls@500000_K10000_swn_r3d5000": "ours + middle 10k, 3D on 5k",
        "middle2 dump50kB.u20_wccn10k_gp10k@500000_K20000_swn": "ours + GPU prefilter union + middle 20k",
        "middle2 dump50kB.u20_wccn10k_gp10k@500000_K20000_swn_r3d3000": "ours + GPU prefilter union + middle 20k, 3D on 3k",
        "middle2 dump50kB.u20_wccn10k_gp10k@500000_K20000_swn_r3d5000": "ours + GPU prefilter union + middle 20k, 3D on 5k",
        "middle2 dump50kB.sum0.5-wtm0.1+csls@500000_K1000_vec": "label-free: wtm default (K1000)",
        "middle2 dump50kB.sum0.5-wtm0.1+csls@500000_K10000_swn_r3d5000": "label-free: wtm + middle 10k, 3D on 5k",
        "middle2 dump50kB.u20_wtm10k_gp10k@500000_K20000_swn_r3d5000": "label-free: wtm + GPU prefilter union + middle 20k, 3D on 5k",
        "middle2 dump50kB.u20_wccn10k_km10k@500000_K20000_swn_r3d5000": "ours + CPU k-mer union + middle 20k, 3D on 5k",
        "middle2 dump50kB.u20_wccn10k_gp10k@500000_K20000_swn_r3d10000": "ours + GPU prefilter union + middle 20k, 3D on 10k",
        "fs_default_B": "Foldseek default", "fs_ms10k_B": "Foldseek max-seqs 10k", "fs_exhinf_B": "Foldseek exhaustive", "fs_exh_B": "Foldseek exhaustive with -e 10 (not the protocol setting)", "fsgpu_default_B": "Foldseek-GPU default", "fsgpu_ms10k_B": "Foldseek-GPU max-seqs 10k", "fs_s4_B": "Foldseek -s 4", "fs_ms100k_B": "Foldseek max-seqs 100k"}
for k, lab in (("fast_K500", "tool fast (engine, K1 500)"), ("default", "tool default (engine, K1 1000)"), ("sensitive_K2000", "tool sensitive (engine, K1 2000, 3D on 1k)"),
               ("middle10k_w5k", "tool middle 10k, 3D on 5k (engine)"), ("union_gp20k_w5k", "tool GPU-prefilter union 20k, 3D on 5k (engine)")):
    pick[f"middle2 eng_{k}@B_K0_swn"] = lab
for k in m:   # smaller unions (p1u_budget3d), if present
    if k.startswith("middle2 dump50kB.u1") and "r3d" in k:
        u = k.split("dump50kB.")[1].split("@")[0]; pick[k] = f"ours + GPU prefilter union {u} + 3D on {k.split('r3d')[1][0]}k"
with open('paper_rows/tab12b_holdout.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"])
    for k, lab in pick.items():
        if k not in m: continue
        r = m[k]
        for mt, key in (("struct_P@100", "structure_tm0.5_precision@100"), ("struct_P@300", "structure_tm0.5_precision@300"), ("struct_P@1000", "structure_tm0.5_precision@1000"), ("scope_sf_R@1000", "scope_sf_labels@1000")):
            w.writerow(["hold-out B, 0.5 M (300 further TEST queries)", "foldseek" if lab.startswith("Foldseek") else "ours", "", lab, mt, round(r[key], 4), "", "", "A40 (borrowed GPU 2) / 8 CPU threads", datetime.date.today().isoformat(), "phase1/holdB_eval.py"])
    for bk, note in (("paired_cluster_bootstrap", "10,000 replicates, clusters = query SCOPe fold (protocol C4)"), ("paired_bootstrap", "10,000 per-query replicates")):
        for k, v in d.get(bk, {}).items():
            a, b = k.rsplit(" @", 1)[0].split(" - "); bb = k.rsplit("@", 1)[1]
            if a in pick and b in pick: w.writerow(["hold-out B, 0.5 M (300 further TEST queries)", "paired difference" if bk == "paired_cluster_bootstrap" else "paired difference (query bootstrap)", "", f"{pick[a]} minus {pick[b]}", f"struct_P@{bb} difference", round(v[0], 4), round(v[1], 4), round(v[2], 4), "", datetime.date.today().isoformat(), f"phase1/holdB_eval.py ({note})"])
print("rows written")
