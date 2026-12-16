"""Recall/precision versus time on both truths at 0.5 M and 5 M (coordinator 22:40 item 4). Accuracy: structure truth
(0p TM >= 0.5, exhaustive runs only; 0.5 M: dense 50k; 5 M: 0.5 M dense 50k + 9 chunks) as fixed-denominator precision
P@100 / P@1000 (recall@1000 is tiny at 5 M because the truth has ~51k targets per query), and SCOPe superfamily recall@1000.
Time per query (ms), one A40 unless stated, from measured stage times (sources in TIME_NOTE); Foldseek CPU: 16 threads on a
shared machine (load 35-130), wall / 300 queries. usage: curve_two_truths.py OUTDIR"""
import sys, os, json, csv, glob
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"
T05 = json.load(open(W + "/phase1/truth/two_truths.json"))["methods"]; T5 = json.load(open(W + "/phase1/truth/two_truths_5M.json"))["methods"]
def fswall(t):
    if t.startswith("fsgpu_") and t.endswith("_all"):
        fs = glob.glob(f"{W}/phase8/fs_gpu_gpu6/{t}_r*.time.json") or glob.glob(f"{W}/phase8/fs_gpu_xlane/{t}_r*.time.json")   # GPU 6 final run first
        return float(np.median([json.load(open(f))["wall_s"] for f in fs])) * 1000 / 300 if fs else None
    # Foldseek CPU: fastest of the first run and the timing repeats (phase8/fs_reps; shared machine -> favour the competitor)
    v = []
    for d in ("fs_scale", "fs_gpu"):
        f = f"{W}/phase8/{d}/{t}.time.json"
        if os.path.exists(f): v.append(json.load(open(f))["wall_s"]); break
    rt = t.replace("fs_s9.5ms100k_", "fs_ms100k_").replace("fs_s9.5ms10k_", "fs_ms10k_")
    v += [json.load(open(f))["wall_s"] for f in glob.glob(f"{W}/phase8/fs_reps/{rt}_r*.time.json")]
    return min(v) * 1000 / 300 if v else None
scan = {"05": 0.02, "5": 0.18}           # Stage-1 scan (phase 3, measured on GPU 6; 5 M: 0.17-0.19)
K1000, K500, K2000 = 8.3, 4.2, 11.0      # final SW + 3D per query: 1000 measured at 5 M on GPU 6; 500 / 2000 estimated (linear)
MID10, MID20 = 26.2, 49.1                # SW over 10k (GPU 6, measured at 5 M) / 20k candidates (borrowed GPU 1, measured at 0.5 M)
FSG10 = {"05": fswall("fsgpu_ms10k_500000"), "5": fswall("fsgpu_ms10k_5000000")}
KMER = {"05": json.load(open(W + "/phase1/kmer20k_500000.time.json"))["prefilter_wall_s"] * 1000 / 300,
        "5": json.load(open(W + "/phase1/kmer20k_5000000.time.json"))["prefilter_wall_s"] * 1000 / 300}
SZ = {"05": ("500000", "0.5 M"), "5": ("5000000", "5 M"), "75": ("all", "7.5 M")}
scan["75"] = 0.25                        # 7.5 M scan: interpolated between 5 M (0.18) and 55 M (1.4-1.7) measurements (estimate)
_f = W + "/phase3/s1_scan_timing_75M.json"   # measured at 7.5 M (p3_scan75M, borrowed A40): replaces the interpolation
if os.path.exists(_f) and "fp16_768_N7503768_B512_thresh" in json.load(open(_f)): scan["75"] = json.load(open(_f))["fp16_768_N7503768_B512_thresh"]["ms_per_query"]
for s_ in ("75",):
    f = W + "/phase1/kmer20k_all.time.json"
    KMER[s_] = json.load(open(f))["prefilter_wall_s"] * 1000 / 300 if os.path.exists(f) else None
FSG10["75"] = None
def gpt(n):
    fs = glob.glob(f"{W}/phase8/fs_gpu_gpu6/gpref20k_{n}_r*.time.json") or glob.glob(f"{W}/phase8/fs_gpu_xlane/gpref20k_{n}_r*.time.json")   # GPU 6 final first
    return float(np.median([json.load(open(f))["wall_s"] for f in fs])) * 1000 / 300 if fs else None
GPREF = {"05": gpt("500000"), "5": gpt("5000000"), "75": gpt("all")}   # Foldseek-GPU ungapped prefilter, borrowed A40, incl. DB load
def mk(tag):  # middle2 key for size s
    return lambda s: f"middle2 {'dump50k.' if s != '05' or tag.startswith('sum') or tag.startswith('t0') else ''}{tag}@{SZ[s][0]}"
def fsk(t): return lambda s: f"{t}_{SZ[s][0]}"
R3 = int(os.environ.get("R3", "3000"))
rows = [  # label, family, key(size), time(size)
 ("0p K1000", "0p", lambda s: mk("t0")(s) + "_K10000_vec", lambda s: scan[s] + K1000),
 ("ours fast (WCCN K500)", "ours", lambda s: mk("sum0.5-wccn0.1+csls")(s) + "_K500_vec", lambda s: scan[s] + K500),
 ("ours default (WCCN K1000)", "ours", lambda s: mk("sum0.5-wccn0.1+csls")(s) + "_K10000_vec", lambda s: scan[s] + K1000),
 ("ours sensitive (WCCN K2000)", "ours", lambda s: mk("sum0.5-wccn0.1+csls")(s) + "_K2000_sw", lambda s: scan[s] + K2000),
 ("ours + middle 10k", "ours", lambda s: mk("sum0.5-wccn0.1+csls")(s) + "_K10000_swn", lambda s: scan[s] + MID10 + K1000),
 ("ours + middle 20k", "ours", lambda s: "middle2 u20_wccn20k@500000_K20000_swn" if s == "05" else None, lambda s: scan[s] + MID20 + K1000),
 ("ours + k-mer union + middle 20k", "union", lambda s: mk("u20_wccn10k_km10k")(s) + "_K20000_swn", lambda s: scan[s] + KMER[s] + MID20 + K1000 if KMER.get(s) else None),
 (f"ours + k-mer union + middle 20k, 3D on {R3 // 1000}k", "union", lambda s: mk("u20_wccn10k_km10k")(s) + f"_K20000_swn_r3d{R3}", lambda s: scan[s] + KMER[s] + MID20 + K1000 * R3 / 1000 if KMER.get(s) else None),
 ("ours + GPU prefilter union + middle 20k", "union", lambda s: mk("u20_wccn10k_gp10k")(s) + "_K20000_swn", lambda s: scan[s] + GPREF[s] + MID20 + K1000 if GPREF.get(s) else None),
 ("ours + GPU prefilter union + middle 20k, 3D on 3k", "union", lambda s: mk("u20_wccn10k_gp10k")(s) + "_K20000_swn_r3d3000", lambda s: scan[s] + GPREF[s] + MID20 + 3 * K1000 if GPREF.get(s) else None),
 ("ours + GPU prefilter union + middle 20k, 3D on 5k", "union", lambda s: mk("u20_wccn10k_gp10k")(s) + "_K20000_swn_r3d5000", lambda s: scan[s] + GPREF[s] + MID20 + 5 * K1000 if GPREF.get(s) else None),
 ("ours + k-mer union + middle 20k, 3D on 5k", "union", lambda s: mk("u20_wccn10k_km10k")(s) + "_K20000_swn_r3d5000", lambda s: scan[s] + KMER[s] + MID20 + 5 * K1000 if KMER.get(s) else None),
 ("ours + middle 10k, 3D on 3k", "ours", lambda s: mk("sum0.5-wccn0.1+csls")(s) + "_K10000_swn_r3d3000", lambda s: scan[s] + MID10 + 3 * K1000),
 ("ours + Foldseek-GPU union + middle 10k", "union", lambda s: mk("union_v5k_fsg5k")(s) + "_K10000_swn", lambda s: scan[s] + FSG10[s] + MID10 + K1000 if FSG10.get(s) else None),
 ("Foldseek -s 4", "fs", fsk("fs_s4"), lambda s: fswall("fs_s4_" + SZ[s][0])),
 ("Foldseek default", "fs", fsk("fs_default"), lambda s: fswall("fs_default_" + SZ[s][0])),
 ("Foldseek max-seqs 10k", "fs", fsk("fs_s9.5ms10k"), lambda s: fswall("fs_s9.5ms10k_" + SZ[s][0])),
 ("Foldseek max-seqs 100k", "fs", fsk("fs_s9.5ms100k"), lambda s: fswall("fs_s9.5ms100k_" + SZ[s][0])),
 ("Foldseek exhaustive", "fs", fsk("fs_exh"), lambda s: fswall("fs_exh_" + SZ[s][0])),
 ("Foldseek-GPU default", "fsg", lambda s: "fs_gpu_default_all" if s == "75" else f"fsgpu_default_{SZ[s][0]}", lambda s: fswall("fsgpu_default_" + SZ[s][0])),
 ("Foldseek-GPU max-seqs 10k", "fsg", lambda s: "fs_gpu_ms10k_all" if s == "75" else f"fsgpu_ms10k_{SZ[s][0]}", lambda s: fswall("fsgpu_ms10k_" + SZ[s][0])),
]
TT = {"05": (T05, "structure_dense_only")}; TT["5"] = (T5, "structure_tm0.5")
f75 = W + "/phase1/truth/two_truths_75M.json"
if os.path.exists(f75): TT["75"] = (json.load(open(f75))["methods"], "structure_tm0.5")
def eng_ms(name):   # engine-internal ms/query, SCOPe + AFDB part, DB open excluded, mean of repeats (p8_e2e_engine, borrowed A40)
    for d in ("e2e_gpu6", "e2e"):   # final GPU 6 run (lane zerop, 05:32) where present, else borrowed A40 (GPU 0)
        v = []
        for r in (1, 2):
            fs = [f"{W}/phase8/{d}/{name}_r{r}_{p}.timing.json" for p in ("scope", "afdb")]
            if all(os.path.exists(f) for f in fs): v.append(sum(json.load(open(f))["internal_total_s"] - json.load(open(f))["db_load_s"] for f in fs) * 1000 / 300)
        if v: return float(np.mean(v))
    return None
MEAS = {("ours + GPU prefilter union + middle 20k, 3D on 5k", "05"): (eng_ms("union_gp20k_w5k") + GPREF["05"]) if eng_ms("union_gp20k_w5k") else None,
        ("ours fast (WCCN K500)", "05"): eng_ms("fast_K500"), ("ours sensitive (WCCN K2000)", "05"): eng_ms("sensitive_K2000"),
        ("ours default (WCCN K1000)", "05"): eng_ms("default"), ("ours + middle 10k", "05"): eng_ms("middle10k"),
        ("ours + middle 10k, 3D on 3k", "05"): eng_ms("middle10k_w3k"),
        ("ours + GPU prefilter union + middle 20k, 3D on 3k", "05"): (eng_ms("union_gp20k_w3k") + GPREF["05"]) if eng_ms("union_gp20k_w3k") else None}
for s_ in ("5", "75"):   # engine stages after Stage 1 do not depend on N (they see K1 candidates); scan and prefilter measured at N
    for lab, e in (("ours default (WCCN K1000)", "default"), ("ours + middle 10k", "middle10k"), ("ours + middle 10k, 3D on 3k", "middle10k_w3k")):
        if eng_ms(e): MEAS[(lab, s_)] = eng_ms(e) + scan[s_] - scan["05"]
    for lab, e in (("ours fast (WCCN K500)", "fast_K500"), ("ours sensitive (WCCN K2000)", "sensitive_K2000")):
        if eng_ms(e): MEAS[(lab, s_)] = eng_ms(e) + scan[s_] - scan["05"]
    if eng_ms("union_gp20k_w5k") and GPREF.get(s_): MEAS[("ours + GPU prefilter union + middle 20k, 3D on 5k", s_)] = eng_ms("union_gp20k_w5k") + GPREF[s_] + scan[s_] - scan["05"]
    if eng_ms("union_gp20k_w3k") and GPREF.get(s_): MEAS[("ours + GPU prefilter union + middle 20k, 3D on 3k", s_)] = eng_ms("union_gp20k_w3k") + GPREF[s_] + scan[s_] - scan["05"]
for s_, sz in (("05", "500000"), ("5", "5000000"), ("75", "all")):   # k-mer prefilter: fastest of first run and repeats
    rep = [json.load(open(f))["wall_s"] * 1000 / 300 for f in glob.glob(f"{W}/phase8/fs_reps/kmer20k_{sz}_r*.time.json")]
    if rep: KMER[s_] = min([KMER[s_]] + rep) if KMER.get(s_) else min(rep)
def eng_scale_ms(name, sz):   # engine at 5 M / 7.5 M (p8_eng_scale*: candidates streamed from host, v8 int16 kernel), excl. DB open
    for dd, b in (("eng_scale_gpu6", "v10g8"), ("eng_scale", "v10g8"), ("eng_scale", "v8")):   # final GPU 6 run, then borrowed A40 v10, then v8 (identical lists)
        v = []
        for r in (1, 2):
            fs = [f"{W}/phase8/{dd}/{name}_{sz}_{b}_r{r}_{p}.timing.json" for p in ("scope", "afdb")]
            if all(os.path.exists(f) for f in fs): v.append(sum(json.load(open(f))["internal_total_s"] - json.load(open(f))["db_load_s"] for f in fs) * 1000 / 300)
        if v: return float(np.mean(v))
    return None
SRC = {}
for s_, sz in (("5", "5000000"), ("75", "all")):
    for lab, e, pre in (("ours fast (WCCN K500)", "fast_K500", None), ("ours sensitive (WCCN K2000)", "sensitive_K2000", None), ("ours default (WCCN K1000)", "default", None), ("ours + middle 10k", "middle10k", None), ("ours + middle 10k, 3D on 3k", "middle10k_w3k", None),
                        ("ours + GPU prefilter union + middle 20k, 3D on 3k", "union_gp20k_w3k", "gp"), ("ours + GPU prefilter union + middle 20k, 3D on 5k", "union_gp20k_w5k", "gp")):
        m = eng_scale_ms(e, sz)
        if m is None:   # not measured at this size: 0.5 M engine time is a lower bound (resident DB), mark as estimate
            if (lab, s_) in MEAS and MEAS[(lab, s_)] is not None: SRC[(lab, s_)] = "estimate: engine time of 0.5 M (resident DB; lower bound) + scan / prefilter measured at N"
            continue
        MEAS[(lab, s_)] = m + scan[s_] + (GPREF.get(s_, 0) if pre else 0); SRC[(lab, s_)] = "engine measured at N (streamed candidates) + scan / prefilter measured at N"
tab = []
for lab, fam, kf, tf in rows:
    for s_, (T, st) in TT.items():
        k = kf(s_)
        if k is None or k not in T: continue
        v = T[k]; t = tf(s_); tm = MEAS.get((lab, s_))
        if tm: t = tm
        tab.append({"pipeline": lab, "family": fam, "size": SZ[s_][1], "ms_per_query": round(t, 1) if t else None, "time_source": ("measured end-to-end in the engine (excl. DB open)" if s_ == "05" else SRC.get((lab, s_), "estimate: engine time of 0.5 M (resident DB; lower bound) + scan / prefilter measured at N")) if tm else ("measured (Foldseek wall / 300)" if fam in ("fs", "fsg") else ("sum of measured stages" if s_ == "05" else "estimate: sum of stages (middle / 3D stages measured at 0.5 M, resident; lower bound at this size)")),
                    "struct_P@100": round(v[st + "_precision@100"], 3), "struct_P@1000": round(v[st + "_precision@1000"], 3),
                    "struct_R@1000": round(v[st + "@1000"], 4), "scope_sf_R@1000": round(v["scope_sf_labels@1000"], 3), "list_len": round(v["mean_list_len"])})
# time reference (owner 08:10): Foldseek-GPU, the main Foldseek competitor, at the same size (default and max-seqs 10k)
for r in tab:
    ref = {x["pipeline"]: x["ms_per_query"] for x in tab if x["size"] == r["size"] and x["family"] == "fsg" and x["ms_per_query"]}
    d = next((v for k, v in ref.items() if "default" in k), None); m = next((v for k, v in ref.items() if "10k" in k), None)
    r["x_FoldseekGPU_default_time"] = round(r["ms_per_query"] / d, 2) if d and r["ms_per_query"] else None
    r["x_FoldseekGPU_ms10k_time"] = round(r["ms_per_query"] / m, 2) if m and r["ms_per_query"] else None
os.makedirs(out, exist_ok=True)
with open(out + "/curve_two_truths.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(tab[0])); w.writeheader(); w.writerows(tab)
col = {"0p": "#888888", "ours": "#1f5fa8", "union": "#2a9d8f", "fs": "#c0392b", "fsg": "#e67e22"}
szs = [x for x in ("0.5 M", "5 M", "7.5 M") if any(r["size"] == x for r in tab)]
fig, ax = plt.subplots(2, len(szs), figsize=(4 * len(szs), 6.4), squeeze=False)
for j, sz in enumerate(szs):
    for i, (m, yl) in enumerate((("struct_P@1000", "structure truth precision@1000"), ("scope_sf_R@1000", "SCOPe superfamily recall@1000"))):
        a = ax[i, j]
        for r in tab:
            if r["size"] != sz or not r["ms_per_query"]: continue
            a.scatter(r["ms_per_query"], r[m], color=col[r["family"]], s=22, zorder=3)
            a.annotate(r["pipeline"], (r["ms_per_query"], r[m]), fontsize=5, xytext=(3, 2), textcoords="offset points")
        a.set_xscale("log"); a.set_title(f"{sz} entries", fontsize=9); a.set_ylabel(yl, fontsize=8); a.set_xlabel("ms per query", fontsize=8)
fig.tight_layout(); fig.savefig(out + "/curve_two_truths.png", dpi=180); fig.savefig(out + "/curve_two_truths.pdf")
os.makedirs(W + "/phase8/paper_rows", exist_ok=True)
import datetime
with open(W + "/phase8/paper_rows/tab12_two_truths_curve.csv", "w", newline="") as f:   # long schema of the paper data files
    w = csv.writer(f); w.writerow(["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"])
    for r in tab:
        for m in ("ms_per_query", "x_FoldseekGPU_default_time", "x_FoldseekGPU_ms10k_time", "struct_P@100", "struct_P@1000", "struct_R@1000", "scope_sf_R@1000", "list_len"):
            if r[m] is not None: w.writerow([f"AFDB scale {r['size']} (300 TEST queries)", r["family"], r["time_source"], r["pipeline"], m, r[m], "", "", "A40 / 16 CPU threads", datetime.date.today().isoformat(), "phase8/curve_two_truths.py"])
for r in tab: print(r)
