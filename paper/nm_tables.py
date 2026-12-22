#!/usr/bin/env python3
"""Main-text tables of the search paper, written from the run records to data/nm_*.csv (2026-12-22 rewrite). Every row states one
configuration for which bytes, time and accuracy were all measured; a configuration whose run is missing is left out and
listed as pending by structure.py."""
import csv, glob, json, os, re, statistics as st
from collections import defaultdict
Z = "/home/noahh/frontier_testbed/zerop_master"; R = Z + "/e_review"; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NE, NR = 7503768, 1965784514; L = NR / NE
J = lambda f: json.load(open(f)) if os.path.exists(f) else None


def write(name, cols, rows):
    if not rows: return
    with open(f"{D}/{name}", "w", newline="") as h: w = csv.writer(h); w.writerow(cols); w.writerows(rows)
    print(name, len(rows), "rows")


# ---- bytes per residue by component
AF = "/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50"; g = lambda *s: sum(os.path.getsize(AF + x) for x in s) / NR
lz = J(R + "/lz/store_size.json"); enc = J(R + "/lz/enc0.json") or {}; v2 = J(R + "/v2/scale/build_all.json")
aa = enc["ideal_bpr_aa"] / 8; code = 33 / L; tdi = J(R + "/e2e/e2e_timing.json")["tdi_bytes"]["B_per_res"]
ours = {"C-alpha coordinates": lz["zcd"] / NR - aa, "amino acids": aa, "3Di string": tdi, "names, offsets, headers": (lz["zci"] + lz["znm"]) / NR, "first-stage index": code}
fs = {"C-alpha coordinates": g("_ca", "_ca.index"), "amino acids": g("", ".index"), "3Di string": g("_ss", "_ss.index"), "names, offsets, headers": g("_h", "_h.index", ".lookup"), "first-stage index": 1979002964 / NR}
vf = v2["files"]; v2b = {"C-alpha coordinates": vf["afdb_all.ca_d16"] / NR, "amino acids": vf["afdb_all.aa"] / NR, "3Di string": None, "names, offsets, headers": vf["afdb_all.meta"] / NR, "first-stage index": vf["afdb_all.diag_d256_b1.diagidx"] / NR}
f2 = lambda x: "" if x is None else round(x, 2)
write("nm_bytes.csv", ["component", "this work", "Foldseek-GPU", "zerop v2"], [[k, f2(ours[k]), f2(fs[k]), f2(v2b[k])] for k in ours] +
      [["total", f2(sum(ours.values())), f2(sum(fs.values())), f2(sum(x for x in v2b.values() if x))], ["total at 1 billion entries (TB)"] + [f2(sum(x for x in d.values() if x) * L * 1e9 / 1e12) for d in (ours, fs, v2b)]])
TOT = {"o": sum(ours.values()), "f": sum(fs.values()), "v": sum(x for x in v2b.values() if x)}

# ---- time per query at 7.5 M, batch of 300 queries, one A40
e2e = J(R + "/e2e/e2e_timing.json"); sp = J(R + "/sp/sp_timing.json")
scan = next(x["ms_per_query"] for x in e2e["scan"] if x["N"] == NE and x["bits"] == 256 and x["B"] == 30); warm = next(x["ms_per_query"] for x in sp["warm_pca"] if x["S"] == 30000 and x["B"] == 30)
feat = {K: st.mean(x["ms_per_query"] for x in sp["expand"] if x["K"] == K and x["B"] == 300 and x["ver"] == "v2") for K in (3000, 10000)}
dec = defaultdict(float)
for l in open(R + "/nm/e2/decode_ids.txt"):
    m = re.match(r"ids_K(\d+)_b300_0 s\d (\{.*\})", l)
    if m: dec[int(m.group(1))] += 1000 * json.loads(m.group(2))["best_sec"] / 300
def eng(d, K, tag):
    t = 0
    for f in glob.glob(f"{R}/nm/{d}/*{tag}*_K{K}_*timing.json"): t += J(f)["ms_per_query"] * J(f)["n_queries"] / 300
    return t or None
gp = st.median(J(f)["wall_s"] for f in glob.glob(Z + "/phase8/fs_gpu_gpu6/gpref20k_all_r*.time.json")) * 1000 / 300
lad = defaultdict(list)
for f in glob.glob(R + "/nm/e5/fsgpu_*_r*.json"): x = J(f); lad[(re.sub(r"_[^_]+$", "", x["tag"]), x["size"])].append(1000 * x["wall_s"] / x["n_queries"])
fsms = lambda c: st.median(lad[("fsgpu_" + c, "all")])
v2ms = 557.75
write("nm_time_stages.csv", ["shortlist", "first stage", "rerank of 30,000 (host RAM)", "decode", "feature computation", "alignment and 3D rescoring", "total ms/query"],
      [[f"embedding, {K:,}", round(scan, 1), round(warm, 1), round(dec[K], 1), round(feat[K]), round(eng("e2", K, "pca256i8"), 1), round(scan + warm + dec[K] + feat[K] + eng("e2", K, "pca256i8"))] for K in (3000, 10000)] +
      ([["3Di scan, 10,000", round(gp, 1), 0, round(dec[10000], 1), round(feat[10000]), round(eng("e15", 10000, "gp10k"), 1), round(gp + dec[10000] + feat[10000] + eng("e15", 10000, "gp10k"))]] if eng("e15", 10000, "gp10k") else []))

# ---- one table: bytes, memory, time, accuracy
tm = J(R + "/e3/pooled_tm.json")["scales"]["75M"]["methods"]; e4 = J(R + "/nm/e4_recall.json")["scales"]["75M"]["methods"]
P = "2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all"; W = "2lvl:sum0.5-wccn0.1-itq256a+csls>sum0.5-wccn0.1-pca256i8+csls@0.004@all"
rows = []
def add(name, B, gpu, ms, key):
    if key not in tm or ms is None: return
    a, r = tm[key], e4.get(key, {})
    rows.append([name, round(B, 2), round(B * L * 1e9 / 1e12, 2), gpu, round(ms), round(a["P@100_query"], 3), round(a["P@1000_query"], 3), round(r["R@1000_top100_query"], 3) if r else ""])
T = lambda K, d="e2", tag="pca256i8": (lambda e: None if e is None else scan + warm + dec[K] + feat[K] + e)(eng(d, K, tag))
add("this work, embedding first stage, 3,000 candidates", TOT["o"], 33, T(3000), f"e2_75M:dump50k.{P}_K3000_swn")
add("this work, embedding first stage, 10,000 candidates", TOT["o"], 33, T(10000), f"e2_75M:dump50k.{P}_K10000_swn_r3d3000")
add("this work, supervised embedding, 10,000 candidates", TOT["o"], 33, T(10000), f"e2w_75M:dump50k.{W}_K10000_swn_r3d3000")   # engine time of the same pipeline without the metric
e15 = eng("e15", 10000, "gp10k")
# E15 ran next to another GPU program (streamed, slower kernel): its time is an upper bound until a clean run exists
add("this work, 3Di scan as first stage, 10,000 candidates (time: upper bound, GPU was shared)", TOT["o"] - code, 264, None if e15 is None else gp + dec[10000] + feat[10000] + e15, "e15_75M:dump50k.gp10k@all_K10000_swn_r3d3000")
add("Foldseek-GPU, default", TOT["f"], 264, fsms("default"), "fs_gpu_default_all"); add("Foldseek-GPU, -e inf", TOT["f"], 264, fsms("einf"), "fs_gpu_einf_all")
add("Foldseek-GPU, --max-seqs 10000 -e inf", TOT["f"], 264, fsms("ms10keinf"), "fs_gpu_ms10keinf_all"); add("zerop v2, GPU + 3D", TOT["v"], 2762, v2ms, "v2_diag_r3d_all")
write("nm_main.csv", ["method", "disk B/residue", "disk TB at 1 billion", "first-stage index, B/entry", "ms/query at 7.5 M", "P@100", "P@1000", "recall of 100 nearest neighbours"], rows)

# ---- share of the 100 nearest neighbours that survive the first stage
rows = []
C = {}
for f in ("e4c_ceiling.json", "e4c_ceiling_timed.json", "e4c_ceiling_3di.json", "e4c_ceiling_w.json"):
    for k, v in (J(f"{R}/nm/{f}") or {"dumps": {}})["dumps"].items(): C[k.replace("dump50k.", "").replace(".npz", "")] = v
for lab, key in (("3Di scan (Foldseek-GPU prefilter)", "gp20k@all"), ("embedding, full vectors", "sum0.5+csls@all"), ("embedding, full vectors, supervised metric", "sum0.5-wccn0.1+csls@all"),
                 ("embedding, as timed (32 B codes)", P), ("supervised embedding, as timed", W), ("union of supervised embedding and 3Di scan", "u20_wccn10k_gp10k@all")):
    for k, v in C.get(key, {}).items():
        m = re.match(r"ceiling@(\d+)_query", k)
        if m and v == v: rows.append([lab, int(m.group(1)), round(v, 3)])
g4 = J(R + "/nm/e4d_gate.json")
for lab, key in (("embedding, full vectors", "full vectors"), ("embedding, full vectors, supervised metric", "full vectors, WCCN"), ("32 B codes alone", "32 B codes"), ("32 B codes alone, supervised metric", "32 B codes, WCCN")):
    for f, v in ((g4 or {"methods": {}})["methods"].get(key) or {"kept": {}})["kept"].items():
        if float(f) >= 0.01 or "codes" in lab: rows.append([lab, int(float(f) * NE), round(v, 3)])
write("nm_ceiling.csv", ["first stage", "entries kept", "share of the 100 nearest neighbours"], sorted(rows, key=lambda r: (r[0], r[1])))

# ---- held-out query set B
hb = J(R + "/nm/e3/holdB75.json"); N = {"fsgpu_default_B75": "Foldseek-GPU, default", "fsgpu_einf_B75": "Foldseek-GPU, -e inf", "fsgpu_ms10keinf_B75": "Foldseek-GPU, --max-seqs 10000 -e inf", "v2_diag_r3d_B75": "zerop v2, GPU + 3D",
     "ours:dump50kB.2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all_K3000_swn": "this work, embedding first stage, 3,000 candidates", "ours:dump50kB.gp10k@all_K10000_swn_r3d3000": "this work, 3Di scan as first stage, 10,000 candidates"}
write("nm_holdB.csv", ["method", "P@100", "P@1000", "P@100, shorter chain", "P@1000, shorter chain"], [[n] + [round(hb["methods"][k][c], 3) for c in ("P@100_query", "P@1000_query", "P@100_shorter", "P@1000_shorter")] for k, n in sorted(N.items(), key=lambda x: x[1]) if k in hb["methods"]])

# ---- time against database size (Foldseek-GPU) and the linear cost per million entries
s = {"500000": .5, "1000000": 1, "2000000": 2, "5000000": 5, "all": NE / 1e6}
rows = [[c, s[n], round(st.median(v), 1)] for (c, n), v in sorted(lad.items(), key=lambda x: (x[0][0], s[x[0][1]]))]
write("nm_fs_ladder.csv", ["setting", "million entries", "ms/query"], [[r[0].replace("fsgpu_", "").replace("ms10keinf", "--max-seqs 10000 -e inf").replace("einf", "-e inf")] + r[1:] for r in rows])
for c in ("default", "ms10keinf"): print(c, "ms per million entries, 5 to 7.5 M:", round((st.median(lad[("fsgpu_" + c, "all")]) - st.median(lad[("fsgpu_" + c, "5000000")])) / (s["all"] - 5), 1))
