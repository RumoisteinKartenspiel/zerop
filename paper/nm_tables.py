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
aa = enc["ideal_bpr_aa"] / 8; code = 33 / L; zl = J(R + "/nm/e24/loader.json"); tdi = zl["z3d_bytes_afdb"] / zl["residues_afdb"]
ours = {"C-alpha coordinates": lz["zcd"] / NR - aa, "amino acids": aa, "3Di string": tdi, "names, offsets, headers": (lz["zci"] + lz["znm"]) / NR, "first-stage index": code}
fs = {"C-alpha coordinates": g("_ca", "_ca.index"), "amino acids": g("", ".index"), "3Di string": None, "names, offsets, headers": g("_h", "_h.index", ".lookup"), "first-stage index": (1979002964 + 162961182) / NR}
vf = v2["files"]; v2b = {"C-alpha coordinates": vf["afdb_all.ca_d16"] / NR, "amino acids": vf["afdb_all.aa"] / NR, "3Di string": None, "names, offsets, headers": vf["afdb_all.meta"] / NR, "first-stage index": vf["afdb_all.diag_d256_b1.diagidx"] / NR}
f2 = lambda x: "" if x is None else round(x, 2)
sm = lambda d: sum(x for x in d.values() if x)
PCA = 256 / L   # rerank vectors of the embedding first stage: a PCA of the joined vector, cannot be rebuilt from the 3Di string alone
for d in (ours, fs, v2b): d["rerank vectors"] = PCA if d is ours else None
scan3 = {**ours, "first-stage index": None, "rerank vectors": None}
fsn = {**fs, "C-alpha coordinates": None}
CO = (scan3, ours, fsn, fs, v2b)
write("nm_bytes.csv", ["component", "this work", "embedding first stage", "Foldseek-GPU without C-alpha", "Foldseek-GPU", "zerop v2"], [[k] + [f2(d[k]) for d in CO] for k in ours] + [["total"] + [f2(sm(d)) for d in CO], ["total at 1 billion entries (TB)"] + [f2(sm(d) * L * 1e9 / 1e12) for d in CO]])
TOT = {"o": sm(ours), "3": sm(scan3), "f": sm(fs), "v": sm(v2b)}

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
v2ms = None   # set below from the same wall-time record as the 10,000-candidate run
# 3Di scan: E17 measures every stage on the candidates of the scan. Until it has run, feature and decode time of the embedding run are scaled by the number of residues of the candidates (700.5 M
# against 323.0 M; time per residue is the same at 3,000 and 10,000 candidates), and the alignment time is that of E15, which shared the GPU: an estimate, marked "~".
e17 = J(R + "/nm/e17/times.json") or {}; e15 = eng("e15", 10000, "gp10k"); UB = "~"; RS = 700.499118 / 323.002467
def st17(K):
    cl = lambda n, f="wall_s": (lambda v: 1000 * st.median(v) / 300 if v else None)([r[f] for r in e17.get(f"{n}_K{K}", []) if r["clean"]])
    x = [cl("scan"), cl("decode", "decode_s"), cl("features"), cl("align", "engine_s")]
    return x
s3 = st17(10000); s3k = st17(3000); s3k = s3k if all(v is not None for v in s3k) else None; MEAS = [v is not None for v in s3]
if all(MEAS): UB = ""
else: s3 = [a if a is not None else b for a, b in zip(s3, [gp, dec[10000] * RS, feat[10000] * RS, e15])]   # measured where E17 has a value, else the estimate
R1 = lambda v: UB + (f"{v:.0f}" if v >= 100 else f"{v:.1f}")
# this work: string search of Foldseek-GPU without C-alpha (E22) + zresc (E24). One measured command once zr_e24_time has run, until then the sum of the two parts, marked "~"
qr = lambda f: (lambda v: 1000 * st.median(v) / 300 if v else None)([r["wall_s"] for r in (J(f) or []) if r["clean"]])
v2ms = qr(R + "/nm/e21/time_k1000.json")
ladder = [[f"{d['entries']:,}" , round(st.median(v), 1)] for d, v in ((J(f"{R}/nm/e20/k{k}_r1.json"), [1000 * J(f"{R}/nm/e20/k{k}_r{r}.json")["wall_s"] / 300 for r in (1, 2, 3)]) for k in (1, 2, 5, 10, 20))]
write("nm_scan_ladder.csv", ["entries", "ms/query"], ladder)
z = J(R + "/nm/e24/stages_cpu.json"); fsn_ms = qr(R + "/nm/e22/time_noca_ms10keinf.json"); NEW = {k: qr(R + f"/nm/e24/time_{k}.json") for k in ("dp3k", "fast")}; NEWT = {k: (round(NEW[k]) if NEW[k] else f"~{fsn_ms + z[k + '_ms']:.0f}") for k in NEW}
write("nm_time_stages.csv", ["shortlist", "first stage", "rerank of 30,000 (host RAM)", "decode", "feature computation", "alignment and 3D rescoring", "total ms/query"],
      [[f"embedding, {K:,}, feature alignment", round(scan, 1), round(warm, 1), round(dec[K], 1), round(feat[K]), round(eng("e2", K, "pca256i8"), 1), round(scan + warm + dec[K] + feat[K] + eng("e2", K, "pca256i8"))] for K in (3000, 10000)] +
      [["this work: 3Di scan, 10,000, string alignment", round(s3[0], 1), "", f"~{z['decode_ms']:.0f}", "", f"~{fsn_ms - s3[0] + z['dp3k_ms'] - z['decode_ms']:.0f}", NEWT["dp3k"]]] +
      [["3Di scan, 10,000, feature alignment", round(s3[0], 1), ""] + [f"{v:.1f}" if m else R1(v) for v, m in zip(s3[1:], MEAS[1:])] + [R1(sum(s3))]] + ([["3Di scan, 3,000, feature alignment", round(s3k[0], 1), ""] + [round(v, 1) for v in s3k[1:]] + [round(sum(s3k))]] if s3k else []))

# ---- one table: bytes, memory, time, accuracy
tm = J(R + "/e3/pooled_tm.json")["scales"]["75M"]["methods"]; e4 = J(R + "/nm/e4_recall.json")["scales"]["75M"]["methods"]
P = "2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all"; W = "2lvl:sum0.5-wccn0.1-itq256a+csls>sum0.5-wccn0.1-pca256i8+csls@0.004@all"
rows = []
def add(name, B, gpu, ms, key):
    if key not in tm or ms is None: return
    a, r = tm[key], e4.get(key, {})
    rows.append([name, round(B, 2), round(B * L * 1e9 / 1e12, 2), gpu, ms if isinstance(ms, str) else round(ms), round(a["P@100_query"], 3), round(a["P@1000_query"], 3), round(r["R@1000_top100_query"], 3) if r else ""])
T = lambda K, d="e2", tag="pca256i8": (lambda e: None if e is None else scan + warm + dec[K] + feat[K] + e)(eng(d, K, tag))
add("this work", TOT["3"], 264, NEWT["dp3k"], "fs_gpu_tmr_dp3k_all")
add("this work, family ranking", TOT["3"], 264, NEWT["dp3k"], "fs_gpu_tmr_family_all")
add("this work, superposition only", TOT["3"], 264, NEWT["fast"], "fs_gpu_tmr_fast_all")
add("embedding first stage, 3,000 candidates", TOT["o"], 33, T(3000), f"e2_75M:dump50k.{P}_K3000_swn")
add("embedding first stage, 10,000 candidates", TOT["o"], 33, T(10000), f"e2_75M:dump50k.{P}_K10000_swn_r3d3000")
add("supervised embedding, 10,000 candidates", TOT["o"], 33, T(10000), f"e2w_75M:dump50k.{W}_K10000_swn_r3d3000")   # engine time of the same pipeline without the metric
add("3Di scan with feature alignment, 10,000 candidates", TOT["3"], 264, R1(sum(s3)), "e15_75M:dump50k.gp10k@all_K10000_swn_r3d3000")
if s3k: add("3Di scan with feature alignment, 3,000 candidates", TOT["3"], 264, sum(s3k), "e17_75M:dump50k.gp10k@all_K3000_swn")
for c_, n_ in (("default", "default"), ("ms10keinf", "--max-seqs 10000 -e inf")): add(f"Foldseek-GPU without C-alpha, {n_}", TOT["f"] - fs["C-alpha coordinates"], 264, qr(R + f"/nm/e22/time_noca_{c_}.json"), f"fs_gpu_noca_{c_}_all")
add("Foldseek-GPU, default", TOT["f"], 264, fsms("default"), "fs_gpu_default_all"); add("Foldseek-GPU, -e inf", TOT["f"], 264, fsms("einf"), "fs_gpu_einf_all")
add("Foldseek-GPU, --max-seqs 10000 -e inf", TOT["f"], 264, fsms("ms10keinf"), "fs_gpu_ms10keinf_all"); add("zerop v2, GPU + 3D, 1,000 candidates", TOT["v"], 2762, v2ms, "v2_diag_r3d_all")
add("zerop v2, GPU + 3D, 10,000 candidates", TOT["v"], 2762, qr(R + "/nm/e21/time_k10000.json"), "v2_diag_r3d_k10k_all")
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
hb = J(R + "/nm/e3/holdB75.json"); N = {"fsgpu_default_B75": "Foldseek-GPU, default", "fsgpu_einf_B75": "Foldseek-GPU, -e inf", "fsgpu_ms10keinf_B75": "Foldseek-GPU, --max-seqs 10000 -e inf", "fsgpu_noca_default_B75": "Foldseek-GPU without C-alpha, default", "fsgpu_noca_ms10keinf_B75": "Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", "v2_diag_r3d_B75": "zerop v2, GPU + 3D, 1,000 candidates", "v2_diag_r3d_k10k_B75": "zerop v2, GPU + 3D, 10,000 candidates",
     "ours:dump50kB.2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all_K3000_swn": "embedding first stage, 3,000 candidates", "ours:dump50kB.gp10k@all_K10000_swn_r3d3000": "3Di scan with feature alignment, 10,000 candidates", "fsgpu_tmr_dp3k_B75": "this work", "fsgpu_tmr_family_B75": "this work, family ranking", "fsgpu_tmr_fast_B75": "this work, superposition only"}
write("nm_holdB.csv", ["method", "P@100", "P@1000", "P@100, shorter chain", "P@1000, shorter chain"], [[n] + [round(hb["methods"][k][c], 3) for c in ("P@100_query", "P@1000_query", "P@100_shorter", "P@1000_shorter")] for k, n in sorted(N.items(), key=lambda x: (not x[1].startswith("this"), x[1])) if k in hb["methods"]])

# ---- time against database size (Foldseek-GPU) and the linear cost per million entries
s = {"500000": .5, "1000000": 1, "2000000": 2, "5000000": 5, "all": NE / 1e6}
rows = [[c, s[n], round(st.median(v), 1)] for (c, n), v in sorted(lad.items(), key=lambda x: (x[0][0], s[x[0][1]]))]
write("nm_fs_ladder.csv", ["setting", "million entries", "ms/query"], [[r[0].replace("fsgpu_", "").replace("ms10keinf", "--max-seqs 10000 -e inf").replace("einf", "-e inf")] + r[1:] for r in rows])
for c in ("default", "ms10keinf"): print(c, "ms per million entries, 5 to 7.5 M:", round((st.median(lad[("fsgpu_" + c, "all")]) - st.median(lad[("fsgpu_" + c, "5000000")])) / (s["all"] - 5), 1))


# ==== Extended Data and Supplementary tables (2026-12-22), one readable table each
rd = lambda n: list(csv.DictReader(open(f"{D}/{n}")))
ci = lambda r, d=3, sg="": f"{float(r['value']):{sg}.{d}f} [{float(r['ci_lo']):{sg}.{d}f}, {float(r['ci_hi']):{sg}.{d}f}]" if r and r["ci_lo"] else (f"{float(r['value']):{sg}.{d}f}" if r else "")
def pick(rows, **k): return next((r for r in rows if all(r[a] == b for a, b in k.items())), None)
LV = ("family", "superfamily", "fold")
v13 = rd("tab13_v2_head_to_head.csv"); hh = rd("tab2_head_to_head.csv"); SC = "SCOPe40 TEST (7,814 q)"
b14 = [r for r in rd("tab14_1b_databank.csv") if r["SCOPe TEST ROC5"].strip().startswith("0.913")]
E25 = {b: J(R + f"/nm/e25/eval_{b}.json") for b in ("scope", "cath")}; c25 = lambda b, k, lv: "{:.3f} [{:.3f}, {:.3f}]".format(*E25[b][k][lv]); D25 = (("this work, 10,000 candidates", "10000 dp"), ("this work, family ranking, 10,000 candidates", "family"), ("this work, 1,000 candidates", "1000 dp"), ("Foldseek string search without C-alpha, 10,000 candidates", "10000 string"))
E31 = {b: J(R + f"/nm/e31/eval_{b}.json") for b in ("scope", "cath")}; c31 = lambda b, lv: "{:.3f} [{:.3f}, {:.3f}]".format(*E31[b]["v2 10,000"][lv]); d31 = lambda b, k, lv: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*(lambda x: (-x[0], -x[2], -x[1]))(E31[b]["v2 10,000 - " + k][lv]))   # E31: zerop v2 (b369db8) with 10,000 candidates
N25 = [[n] + [c25("scope", k, l) for l in LV] for n, k in D25]
rows = [["vector as first stage, lossy coordinates"] + [x.strip() for x in b14[0]["SCOPe TEST ROC5"].split("/")]] if b14 else []
for n, st_ in (("vector as first stage, exact coordinates and uncompressed vectors", "M2 = M1 + 3Di 3-mer vector, K 1000"), ("zerop v2, GPU + 3D", "GPU diag prefilter + 3D score (upstream b369db8)"), ("zerop v2, CPU", "CPU (upstream b369db8)")):
    rows.append([n] + [ci(pick(v13, setting=st_, metric=f"ROC5_excl_{l}")) for l in LV])
rows.insert(next(i for i, r in enumerate(rows) if r[0] == "zerop v2, GPU + 3D") + 1, ["zerop v2, GPU + 3D, 10,000 candidates"] + [c31("scope", l) for l in LV])
for n, st_ in (("Foldseek-GPU, default", "fsgpu_default_scope"), ("Foldseek-GPU, -e inf", "fsgpu_default_einf_scope"), ("Foldseek-GPU, all targets, -e inf", "fsgpu_maxall_einf_scope")):
    x = [r for r in hh if r["benchmark"] == SC and r["setting"].startswith(st_ + ":")]; rows.append([n] + [ci(pick(x, metric=f"ROC5_excl_{l}")) for l in LV])
write("nm_scope.csv", ["method", "family", "superfamily", "fold"], N25 + rows)
co = rd("tab3_cath_ours.csv"); cb = [r for r in rd("tab0_cath_baselines.csv") if "1,000-query" in r["benchmark"]]; rows = []
for K in ("1000", "2000"):
    x = [r for r in co if r["setting"] == f"fe3_cath_k{K}_sx0.5_cs0.5k50_g35_tmf"]; rows.append([f"vector as first stage, exact coordinates, {int(K):,} candidates"] + [ci(pick(x, metric=f"{l}_roc5_excl")) for l in ("Homology", "Topology")])
for n, m in (("zerop v1, 1,000 candidates", "0p two-stage top-1000 3D-rescored, +sequence"), ("zerop v1, exhaustive", "0p exhaustive 3D-rescored, +sequence (wAA=1.4)")):
    rows.append([n] + [ci(pick(cb, method=m, metric=f"ROC5_excl_{l}")) for l in ("Homology", "Topology")])
for n, st_ in (("Foldseek-GPU, default", "fsgpu_default_cath"), ("Foldseek-GPU, all targets, -e inf", "fsgpu_maxall_einf_cath")):
    x = [r for r in hh if r["benchmark"].startswith("CATH") and r["setting"].startswith(st_ + ":")]; rows.append([n] + [ci(pick(x, metric=f"ROC5_excl_{l}")) for l in ("Homology", "Topology")])
rows.insert(2, ["zerop v2, GPU + 3D", "0.707 [0.660, 0.769]", "0.135 [0.096, 0.187]"]); rows.insert(3, ["zerop v2, GPU + 3D, 10,000 candidates"] + [c31("cath", l) for l in LV[1:]])   # e_review/SUMMARY.md, panel q1000; E31
write("nm_cath.csv", ["method", "homologous superfamily", "topology"], [[n] + [c25("cath", k, l) for l in LV[1:]] for n, k in D25] + rows)
rows = []; d25 = lambda b, a, k, lv: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*E25[b][f"{a} - {k}"][lv])
for b, B, lvs in (("scope", "SCOPe40 test folds", LV), ("cath", "CATH S40", LV[1:])):
    for a, n in (("10000 dp", "this work"), ("family", "this work, family ranking")):
        for k, m in (("Foldseek-GPU default", "Foldseek-GPU, default" + (", -e inf" if b == "scope" else "")), ("Foldseek-GPU all", "Foldseek-GPU, all targets, -e inf"), ("zerop v2", "zerop v2, GPU + 3D")): rows.append([B, n, m] + ([""] if b == "cath" else []) + [d25(b, a, k, l) for l in lvs])
        rows.append([B, n, "zerop v2, GPU + 3D, 10,000 candidates"] + ([""] if b == "cath" else []) + [d31(b, "this work, TM" if a == "10000 dp" else "this work, family", l) for l in lvs])
write("nm_domain_diff.csv", ["benchmark", "search", "minus", "family", "superfamily", "fold or topology"], rows)
# lossy against exact coordinates, same shortlist (32-byte codes, exact rerank, 3,000 candidates, 3,000 rescored in 3D)
Q = "dump50k.2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004@all_K3000_swn_r3d3000"; rows = []
for n, k in (("exact coordinates", "s1_75M:" + Q), ("lossy coordinates", "lz_75M:" + Q)):
    if k in tm: rows.append([n] + [round(tm[k][c], 3) for c in ("P@100_query", "P@1000_query", "P@100_shorter", "P@1000_shorter")] + [round(e4[k][c], 3) for c in ("R@100_top100_query", "R@1000_top100_query")])
write("nm_lossy.csv", ["alignment stage reads", "P@100", "P@1000", "P@100, shorter chain", "P@1000, shorter chain", "neighbours in top 100", "neighbours in top 1,000"], rows)
# paired differences of the search of this paper (E24)
e4p = J(R + "/nm/e4_recall.json")["scales"]["75M"]["paired"]; ev = J(R + "/nm/e24/eval.json"); X = "e15_75M:dump50k.gp10k@all_K10000_swn_r3d3000"; rows = []; c3 = lambda v: "" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
for S, BL in (("A", (("noca", "Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", "fs_gpu_noca_ms10keinf_all"), ("ca", "Foldseek-GPU, --max-seqs 10000 -e inf", "fs_gpu_ms10keinf_all"), ("default", "Foldseek-GPU, default", "fs_gpu_default_all"), ("v2 10k", "zerop v2, GPU + 3D, 10,000 candidates", "v2_diag_r3d_k10k_all"), ("v2", "zerop v2, GPU + 3D, 1,000 candidates", "v2_diag_r3d_all"),
                     ("features", "3Di scan with feature alignment", None), ("exact", "the same search on exact coordinates", None), ("TM-align", "Foldseek-GPU hits reranked by TM-align", None))),
              ("B", (("noca", "Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", None), ("ca", "Foldseek-GPU, --max-seqs 10000 -e inf", None), ("default", "Foldseek-GPU, default", None), ("v2", "zerop v2, GPU + 3D, 1,000 candidates", None), ("v2 10k", "zerop v2, GPU + 3D, 10,000 candidates", None)))):
    for k, n, b in BL:
        q4 = [(lambda v: None if v is None else [v["mean"]] + v["fold_ci"])(e4p.get(f"fs_gpu_tmr_dp3k_all - {b} R@{K} query")) if b else None for K in (100, 1000)]
        rows.append([{"A": "Table 1", "B": "held-out"}[S], n] + [c3(ev[S][f"rescored - {k} {m}"]) for m in ("P@100", "P@1000")] + [c3(v) for v in q4] + [c3(ev[S][f"rescored - {k} sf@1000"])])
write("nm_diff.csv", ["queries", "this work minus", "P@100", "P@1000", "neighbours in top 100", "neighbours in top 1,000", "SCOPe superfamily members in top 1,000"], rows)
# all lists at 7.5 M: precision and neighbour recall
rows = []
for n, k in (("this work", "fs_gpu_tmr_dp3k_all"), ("this work, family ranking", "fs_gpu_tmr_family_all"), ("this work, superposition only", "fs_gpu_tmr_fast_all"), ("this work, all 10,000 hits realigned", "fs_gpu_tmr_dp10k_all"), ("embedding, 3,000 candidates", f"e2_75M:dump50k.{P}_K3000_swn"), ("embedding, 10,000 candidates", f"e2_75M:dump50k.{P}_K10000_swn_r3d3000"), ("supervised embedding, 10,000 candidates", f"e2w_75M:dump50k.{W}_K10000_swn_r3d3000"), ("3Di scan with feature alignment, 10,000 candidates", X),
             ("union of supervised embedding and 3Di scan, 20,000 candidates, exact coordinates", "p1u5:dump50k.u20_wccn10k_gp10k@all_K20000_swn_r3d3000"), ("Foldseek-GPU, default", "fs_gpu_default_all"), ("Foldseek-GPU, -e inf", "fs_gpu_einf_all"), ("Foldseek-GPU, --max-seqs 10000 -e inf", "fs_gpu_ms10keinf_all"), ("Foldseek-GPU, --max-seqs 10000 -e inf, reranked by TM-align", "fs_gpu_rr10kQ_all"), ("Foldseek-GPU without C-alpha, default", "fs_gpu_noca_default_all"), ("Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", "fs_gpu_noca_ms10keinf_all"), ("Foldseek (CPU), exhaustive", "fs_exhinf_all"), ("zerop v2, GPU + 3D, 1,000 candidates", "v2_diag_r3d_all"), ("zerop v2, GPU + 3D, 10,000 candidates", "v2_diag_r3d_k10k_all")):
    if k in tm: rows.append([n] + [round(tm[k][c], 3) for c in ("P@100_query", "P@1000_query", "P@100_shorter", "P@1000_shorter")] + [round(e4[k][c], 3) for c in ("R@100_top100_query", "R@1000_top100_query", "R@1000_top100_shorter")])
write("nm_lists.csv", ["method", "P@100", "P@1000", "P@100, shorter chain", "P@1000, shorter chain", "neighbours in top 100", "neighbours in top 1,000", "neighbours in top 1,000, shorter chain"], rows)
# recall of SCOPe family and superfamily members among 7.5 M entries
rows = []
for n, f in (("embedding, 3,000 candidates", "e2/middle2_75M_e2_K3000_r3d1000.json"), ("embedding, 10,000 candidates", "e2/middle2_75M_e2_K10000_r3d3000.json"), ("3Di scan with feature alignment, 10,000 candidates", "e15/middle2_75M_e15_K10000.json")):
    x = (J(R + "/nm/" + f) or {}).get("variants", {}); v = x.get("swn_r3d3000") or x.get("swn_r3d1000") or x.get("swn")
    if v: rows.append([n, round(v["final_recall"]["superfamily"][2], 3)])
rows = [["this work", round(ev["A"]["rescored"]["sf@1000"], 3)], ["this work, family ranking", round(ev["A"]["family"]["sf@1000"], 3)]] + rows + [["Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", round(ev["A"]["noca"]["sf@1000"], 3)]]
T12 = [r for r in rd("tab12_two_truths_curve.csv") if "7.5 M" in r["benchmark"] and r["metric"] == "scope_sf_R@1000"]
for n, k in (("Foldseek-GPU, default", "Foldseek-GPU default"), ("Foldseek-GPU, --max-seqs 10000", "Foldseek-GPU max-seqs 10k"), ("Foldseek (CPU), exhaustive", "Foldseek exhaustive")): rows.append([n, round(float(pick(T12, setting=k)["value"]), 3)])
for n, k in (("zerop v2, GPU + 3D, 1,000 candidates", "v2"), ("zerop v2, GPU + 3D, 10,000 candidates", "v2 10k")): rows.append([n, round(ev["A"][k]["sf@1000"], 3)])
write("nm_scope_scale.csv", ["method", "SCOPe superfamily members in top 1,000"], rows)
rows = [[f"{K:,}", B] + [round(next(x["ms_per_query"] for x in sp["expand"] if x["K"] == K and x["B"] == B and x["ver"] == v)) for v in ("v1", "v2")] for K in (3000, 10000) for B in (1, 30, 300)]
write("nm_features.csv", ["candidates per query", "queries per batch", "ms/query, first version", "ms/query, version used here"], rows)

# ---- Supplementary
A = rd("tab0_aln_baselines.csv"); rows = []
for bn, lab in (("HOMSTRAD-r800", "HOMSTRAD, 800 pairs"), ("MALIDUP-241", "MALIDUP, 241 pairs"), ("MALISAM-130", "MALISAM, 130 pairs")):
    for key, n in (("0p_swcb_aa00", "zerop v1, structure only"), ("0p_swcb_aa14", "zerop v1, with sequence"), ("fs_exh_at0", "Foldseek, 3Di"), ("fs_exh_at2", "Foldseek, 3Di and amino acids")):
        x = [r for r in A if r["benchmark"] == bn and r["setting"].startswith(key)]; rows.append([lab, n] + [ci(pick(x, metric=m)) for m in ("f1", "prec4", "tm", "lddt")])
write("si_alignment.csv", ["benchmark", "method", "F1", "precision within 4 residues", "TM-score", "LDDT"], rows)
N13 = {"M1 = 0p + CSLS, K 1000": "zerop v1 vector, hub correction", "M2 = M1 + 3Di 3-mer vector, K 1000": "+ 3Di 3-mer vector (this paper)", "M2w = M2 + WCCN (label-fitted), K 1000": "+ supervised metric", "M2, K 2000": "vector of this paper, 2,000 candidates",
       "v2 CPU + CSLS (a 0.5, k 50)": "zerop v2 (CPU) with hub correction", "CSLS-type correction on final scores": "zerop v2, hub correction on final scores", "union of v2 diag list and 0p+CSLS list, v2 scoring": "union of the zerop v2 shortlist and the zerop v1 vector shortlist, zerop v2 scoring",
       "3Di-free M2 (hp7 residue vector instead of 3Di)": "embedding with the 3Di string replaced by a hydrophobicity string"}
rows = [[n] + [ci(pick(v13, setting=k, metric=f"ROC5_excl_{l}")) for l in LV] + [ci(pick(v13, setting=k, metric=f"diff_vs_v2diag3d_{l}"), 3, "+") for l in LV] for k, n in N13.items() if pick(v13, setting=k, metric="ROC5_excl_family")]
write("si_scope_parts.csv", ["first stage", "family", "superfamily", "fold", "family, minus zerop v2", "superfamily, minus zerop v2", "fold, minus zerop v2"], rows)
C5 = [r for r in rd("tab5_codec.csv") if r["method"] == "zcodec"]; rows = []
for bn, p, lab in (("SCOPe40_TEST", "d", "SCOPe40 test domains"), ("AFDB150k", "a", "150,000 AlphaFold entries")):
    for dl in ("0.3", "0.37", "0.41", "0.45", "0.6"):
        x = [r for r in C5 if r["benchmark"] == bn and r["setting"].endswith(f"point={p}{dl}_b8")]; q = lambda m: float(pick(x, metric=m)["value"])
        rows.append([lab, dl, round(q("rmsd_A"), 3), round(q("maxdev_A"), 2), round(q("coord_bits_per_res_ideal"), 2), round(q("aa_bits_per_res_ideal"), 2), round(q("B_per_res_L268_coords_aa_names_offsets"), 2)])
write("si_codec.csv", ["set", "step (Å)", "r.m.s. error (Å)", "largest error (Å)", "coordinates, bits/residue", "amino acids, bits/residue", "coordinates, amino acids and names, B/residue"], rows)
S1 = [r for r in rd("tab1_stage1_recall.csv") if r["version"] == "phase1b"]; rows = []
for sz, lab in (("0", "none"), ("500000", "0.5"), ("2000000", "2"), ("5000000", "5"), ("all", "7.5")):
    for k, n in (("t0", "zerop v1 vector"), ("sum0.5", "+ 3Di 3-mer vector"), ("sum0.5+csls", "+ hub correction (this paper)")):
        x = [r for r in S1 if r["benchmark"].endswith(f"distractors ({sz})") and r["setting"] == k]
        if x: rows.append([lab, n] + [round(float(pick(x, metric=f"recall_{l}@1000")["value"]), 3) for l in LV])
write("si_embedding_scale.csv", ["AlphaFold entries added (million)", "vector", "family", "superfamily", "fold"], rows)
x2 = J(R + "/nm/x2/test_all.json"); NX = {"sum0.5-itq256a+csls": "32-byte code", "qe5:sum0.5-itq256a+csls": "32-byte code, query averaged with its 5 best hits", "2lvl:sum0.5-itq64a+csls>sum0.5-itq256a+csls@0.01": "8-byte code keeps 1 %, then 32-byte code", "2lvl:sum0.5-itq64a+csls>sum0.5-itq256a+csls@0.03": "8-byte code keeps 3 %, then 32-byte code",
      "2lvl:sum0.5-itq128a+csls>sum0.5-itq256a+csls@0.01": "16-byte code keeps 1 %, then 32-byte code", "2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004": "32-byte code keeps 30,000, then 256-byte vector (used in this paper)", "2lvl:qe5:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004": "the same, query averaged with its 5 best hits"}
write("si_cascade.csv", ["first stage", "bytes scanned per entry"] + [f"{l}, top {b:,}" for l in LV for b in (1000, 10000)], [[NX[r["method"]], r["bytes_per_entry"]] + [round(r["recall"][l][i], 3) for l in LV for i in (0, 2)] for r in x2["runs"].values() if r["method"] in NX])
C7 = rd("tab7_scale_contam.csv"); rows = []
for bn, lab in (("SCOPe40 TEST (300 q) + AFDB 500000", "0.5"), ("SCOPe40 TEST (300 q) + AFDB all", "7.5")):
    for m, n in (("0p t0", "zerop v1 vector"), ("ours sum+CSLS", "vector of this paper")):
        x = [r for r in C7 if r["benchmark"] == bn and r["method"] == m]; q = lambda k: round(float(pick(x, metric=k)["value"]), 3)
        rows.append([lab, n, q("frac_afdb_homolog_top1000")] + [y for l in LV for y in (q(f"stage1_recall_plain_{l}@1000"), q(f"stage1_recall_homologs_removed_{l}@1000"))])
write("si_homologs.csv", ["AlphaFold entries added (million)", "vector", "similar structures among the first 1,000"] + [y for l in LV for y in (f"{l}, recall", f"{l}, recall without them")], rows)
# search at 43 million entries (E35/E36)
E36 = J(R + "/nm/e36/eval.json")
write("nm_af50.csv", ["queries", "method", "P@100", "P@1000", "superfamily in first 100", "superfamily in first 1,000"],
      [[s, n] + [round(E36[s][m][k], 3) for k in ("P@100", "P@1000", "sf@100", "sf@1000")] for s in ("A", "B") for m, n in (("rescored, TM-score", "this work"), ("rescored, family", "this work, family ranking"), ("rescored fast", "this work, superposition only"), ("Foldseek without C-alpha", "Foldseek-GPU without C-alpha"), ("Foldseek with C-alpha", "Foldseek-GPU with C-alpha"))])
