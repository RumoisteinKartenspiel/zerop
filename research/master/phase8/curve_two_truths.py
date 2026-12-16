"""Recall/precision versus time on both truths at 0.5 M and 5 M (coordinator 22:40 item 4). Accuracy: structure truth
(0p TM >= 0.5, exhaustive runs only; 0.5 M: dense 50k; 5 M: 0.5 M dense 50k + 9 chunks) as fixed-denominator precision
P@100 / P@1000 (recall@1000 is tiny at 5 M because the truth has ~51k targets per query), and SCOPe superfamily recall@1000.
Time per query (ms), one A40 unless stated, from measured stage times (sources in TIME_NOTE); Foldseek CPU: 16 threads on a
shared machine (load 35-130), wall / 300 queries. usage: curve_two_truths.py OUTDIR"""
import sys, os, json, csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"
T05 = json.load(open(W + "/phase1/truth/two_truths.json"))["methods"]; T5 = json.load(open(W + "/phase1/truth/two_truths_5M.json"))["methods"]
def fswall(t):
    for d in ("fs_scale", "fs_gpu"):
        f = f"{W}/phase8/{d}/{t}.time.json"
        if os.path.exists(f): return json.load(open(f))["wall_s"] * 1000 / 300
    return None
scan = {"05": 0.02, "5": 0.18}           # Stage-1 scan (phase 3, measured on GPU 6; 5 M: 0.17-0.19)
K1000, K500, K2000 = 8.3, 4.2, 11.0      # final SW + 3D per query: 1000 measured at 5 M on GPU 6; 500 / 2000 estimated (linear)
MID10, MID20 = 26.2, 49.1                # SW over 10k (GPU 6, measured at 5 M) / 20k candidates (borrowed GPU 1, measured at 0.5 M)
FSG10 = {"05": fswall("fsgpu_ms10k_500000"), "5": fswall("fsgpu_ms10k_5000000")}
KMER = {"05": json.load(open(W + "/phase1/kmer20k_500000.time.json"))["prefilter_wall_s"] * 1000 / 300,
        "5": json.load(open(W + "/phase1/kmer20k_5000000.time.json"))["prefilter_wall_s"] * 1000 / 300}
rows = [  # label, family, key 0.5 M, key 5 M, time(size)
 ("0p K1000", "0p", "middle2 dump50k.t0@500000_K10000_vec", "middle2 dump50k.t0@5000000_K10000_vec", lambda s: scan[s] + K1000),
 ("ours fast (WCCN K500)", "ours", "middle2 dump50k.sum0.5-wccn0.1+csls@500000_K500_vec", "middle2 dump50k.sum0.5-wccn0.1+csls@5000000_K500_vec", lambda s: scan[s] + K500),
 ("ours default (WCCN K1000)", "ours", "middle2 dump50k.sum0.5-wccn0.1+csls@500000_K10000_vec", "middle2 dump50k.sum0.5-wccn0.1+csls@5000000_K10000_vec", lambda s: scan[s] + K1000),
 ("ours sensitive (WCCN K2000)", "ours", "middle2 dump50k.sum0.5-wccn0.1+csls@500000_K2000_sw", "middle2 dump50k.sum0.5-wccn0.1+csls@5000000_K2000_sw", lambda s: scan[s] + K2000),
 ("ours + middle 10k", "ours", "middle2 dump50k.sum0.5-wccn0.1+csls@500000_K10000_swn", "middle2 dump50k.sum0.5-wccn0.1+csls@5000000_K10000_swn", lambda s: scan[s] + MID10 + K1000),
 ("ours + middle 20k", "ours", "middle2 u20_wccn20k@500000_K20000_swn", None, lambda s: scan[s] + MID20 + K1000),
 ("ours + k-mer union + middle 20k", "union", "middle2 u20_wccn10k_km10k@500000_K20000_swn", "middle2 dump50k.u20_wccn10k_km10k@5000000_K20000_swn", lambda s: scan[s] + KMER[s] + MID20 + K1000),
 ("ours + Foldseek-GPU union + middle 10k", "union", "middle2 union_v5k_fsg5k@500000_K10000_swn", "middle2 dump50k.union_v5k_fsg5k@5000000_K10000_swn", lambda s: scan[s] + FSG10[s] + MID10 + K1000),
 ("Foldseek -s 4", "fs", "fs_s4_500000", "fs_s4_5000000", lambda s: fswall("fs_s4_" + ("500000" if s == "05" else "5000000"))),
 ("Foldseek default", "fs", "fs_default_500000", "fs_default_5000000", lambda s: fswall("fs_default_" + ("500000" if s == "05" else "5000000"))),
 ("Foldseek max-seqs 10k", "fs", "fs_s9.5ms10k_500000", "fs_s9.5ms10k_5000000", lambda s: fswall("fs_s9.5ms10k_" + ("500000" if s == "05" else "5000000"))),
 ("Foldseek exhaustive", "fs", "fs_exh_500000", "fs_exh_5000000", lambda s: fswall("fs_exh_" + ("500000" if s == "05" else "5000000"))),
 ("Foldseek-GPU default", "fsg", "fsgpu_default_500000", "fsgpu_default_5000000", lambda s: fswall("fsgpu_default_" + ("500000" if s == "05" else "5000000"))),
 ("Foldseek-GPU max-seqs 10k", "fsg", "fsgpu_ms10k_500000", "fsgpu_ms10k_5000000", lambda s: fswall("fsgpu_ms10k_" + ("500000" if s == "05" else "5000000"))),
]
tab = []
for lab, fam, k05, k5, tf in rows:
    for s, k, T, st in (("05", k05, T05, "structure_dense_only"), ("5", k5, T5, "structure_tm0.5")):
        if k is None or k not in T: continue
        v = T[k]; t = tf(s)
        tab.append({"pipeline": lab, "family": fam, "size": "0.5 M" if s == "05" else "5 M", "ms_per_query": round(t, 1) if t else None,
                    "struct_P@100": round(v[st + "_precision@100"], 3), "struct_P@1000": round(v[st + "_precision@1000"], 3),
                    "struct_R@1000": round(v[st + "@1000"], 4), "scope_sf_R@1000": round(v["scope_sf_labels@1000"], 3), "list_len": round(v["mean_list_len"])})
os.makedirs(out, exist_ok=True)
with open(out + "/curve_two_truths.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(tab[0])); w.writeheader(); w.writerows(tab)
col = {"0p": "#888888", "ours": "#1f5fa8", "union": "#2a9d8f", "fs": "#c0392b", "fsg": "#e67e22"}
fig, ax = plt.subplots(2, 2, figsize=(8, 6.4))
for j, sz in enumerate(("0.5 M", "5 M")):
    for i, (m, yl) in enumerate((("struct_P@1000", "structure truth precision@1000"), ("scope_sf_R@1000", "SCOPe superfamily recall@1000"))):
        a = ax[i, j]
        for r in tab:
            if r["size"] != sz or not r["ms_per_query"]: continue
            a.scatter(r["ms_per_query"], r[m], color=col[r["family"]], s=22, zorder=3)
            a.annotate(r["pipeline"], (r["ms_per_query"], r[m]), fontsize=5, xytext=(3, 2), textcoords="offset points")
        a.set_xscale("log"); a.set_title(f"{sz} entries", fontsize=9); a.set_ylabel(yl, fontsize=8); a.set_xlabel("ms per query", fontsize=8)
fig.tight_layout(); fig.savefig(out + "/curve_two_truths.png", dpi=180); fig.savefig(out + "/curve_two_truths.pdf")
for r in tab: print(r)
