"""Table 2 rows (owner 08:10): official Foldseek-GPU (da3e122) as a first-class Foldseek row on SCOPe40 and CATH S40, next to
Foldseek CPU (d609cff), 0p and our tool. SCOPe40 TEST folds (7,814 queries) and all 11,211: ROC5 exclusive
(family / superfamily / fold) with 10,000-replicate fold-cluster bootstrap CIs, paired differences (same draws) vs our tool
(default / sensitive), vs Foldseek CPU exhaustive (-e inf) and vs 0p default; sens@FDR 1/5/10 %; ms/query of 3 repeats on GPU 6
(gpuserver-resident DB; ungapped prefilter on the GPU, gapped alignment on 16 CPU threads). CATH: harness evaluator records.
Output phase0/paper_rows/tab2_head_to_head.csv. usage: fsgpu_rows.py"""
import csv, json, glob, os, subprocess, sys
W = "/home/noahh/frontier_testbed/zerop_master"; sys.path.insert(0, W + "/bin"); import zeval
SH = "/dev/shm/zerop_master"; O = W + "/phase0/foldseek_gpu"; H = ["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"]
LV = ("family", "superfamily", "fold"); rows = []; DATE = "2026-12-16"
def tsv(p):
    if os.path.exists(p): return p
    if os.path.exists(p + ".zst"):
        out = SH + "/tmp/" + os.path.basename(p)
        if not os.path.exists(out): subprocess.run(["zstd", "-q", "-d", "-f", p + ".zst", "-o", out], check=True)
        return out
    return None
REF = {"ours tool default": SH + "/runs/toolw2_default.tsv", "ours tool sensitive": SH + "/runs/toolw2_sensitive.tsv",
       "Foldseek CPU exhaustive -e inf (3Di+AA)": SH + "/fs_scope/fs_exh_aa.tsv", "0p default K1000": SH + "/runs/up_gpu_all_k1000_r3d1_aa1.4_1.tsv"}
FSG = sorted(glob.glob(SH + "/fs_scope/fsgpu_*_scope.tsv"))
for qs, bench in (("test", "SCOPe40 TEST (7,814 q)"), ("all", "SCOPe40 all (11,211 q)")):
    E = zeval.scope_evaluator(qs)
    refs = {k: E.eval_tsv(tsv(p)) for k, p in REF.items() if tsv(p)}
    for f in FSG:
        tag = os.path.basename(f)[:-4]; r = E.eval_tsv(f)
        recs = [json.load(open(p)) for p in sorted(glob.glob(f"{O}/{tag}_r*.json"))]
        cmd = recs[0]["cmd"] if recs else ""; hw = "NVIDIA A40 (GPU 6) + AMD EPYC 7643, 16 threads; DB GPU-resident (gpuserver)"
        base = dict(benchmark=bench, method="Foldseek-GPU", version="foldseek-gpu da3e122", setting=f"{tag}: {cmd}", hardware=hw, date=DATE, run_record=f"phase0/foldseek_gpu/{tag}_r1.json")
        for i, rec in enumerate(recs, 1):
            rows.append([base[c] if c in base else "" for c in H[:4]] + [f"ms_per_query_run{i}", rec["ms_per_query"], "", "", hw + f"; load {rec['load_start']}-{rec['load_end']}; other GPU-6 procs at end {rec['other_gpu6_procs_end']}", DATE, base["run_record"]])
        for lv in LV:
            v, lo, hi = E.bootstrap_ci(r, "excl", lv)
            rows.append([base["benchmark"], base["method"], base["version"], base["setting"], f"ROC5_excl_{lv}", v, lo, hi, hw, DATE, base["run_record"]])
            for nm, rr in refs.items():
                d, dlo, dhi = E.paired_bootstrap(r, rr, "excl", lv)
                rows.append([base["benchmark"], base["method"], base["version"], base["setting"], f"diff_vs[{nm}]_{lv}", d, dlo, dhi, "", DATE, ""])
        for k in ("sens_at_fdr1", "sens_at_fdr5", "sens_at_fdr10"):
            if k in r: rows.append([base["benchmark"], base["method"], base["version"], base["setting"], k, r[k], "", "", hw, DATE, base["run_record"]])
    for nm, rr in refs.items():   # the comparison rows in the same evaluator, for one table
        for lv in LV:
            v, lo, hi = E.bootstrap_ci(rr, "excl", lv); rows.append([bench, nm.split(" ")[0] if not nm.startswith("ours") else "ours", "", nm, f"ROC5_excl_{lv}", v, lo, hi, "", DATE, REF[nm]])
        for k in ("sens_at_fdr1", "sens_at_fdr5", "sens_at_fdr10"):
            if k in rr: rows.append([bench, "ours" if nm.startswith("ours") else nm.split(" ")[0], "", nm, k, rr[k], "", "", "", DATE, REF[nm]])
for p in sorted(glob.glob(W + "/h_cath/records/eval_fsgpu_*_cath.json")):
    d = json.load(open(p)); tag = os.path.basename(p)[5:-5]; recs = [json.load(open(x)) for x in sorted(glob.glob(f"{O}/{tag}_r*.json"))]
    base = ["CATH S40 (1,000 q)", "Foldseek-GPU", "foldseek-gpu da3e122", f"{tag}: {recs[0]['cmd'] if recs else ''}"]
    for i, rec in enumerate(recs, 1): rows.append(base + [f"ms_per_query_run{i}", rec["ms_per_query"], "", "", f"A40 GPU 6 + 16 threads; load {rec['load_start']}-{rec['load_end']}", DATE, f"phase0/foldseek_gpu/{tag}_r{i}.json"])
    for lv in ("S35", "Homology", "Topology"):
        e = d["excl"].get(f"{lv}_roc5")
        if e: rows.append(base + [f"ROC5_excl_{lv}", e["value"], e["ci_lo"], e["ci_hi"], "", DATE, f"h_cath/records/eval_{tag}.json"])
    for ref, dd in d.get("paired", {}).items():
        for lv in ("Homology", "Topology"):
            if lv in dd: rows.append(base + [f"diff_vs[0p exhaustive]_{lv}", dd[lv]["diff"], dd[lv]["ci_lo"], dd[lv]["ci_hi"], "", DATE, ""])
    s = d.get("sens_at_fdr", {})
    for k, v in (s.items() if isinstance(s, dict) else []):
        if not isinstance(v, (dict, list)): rows.append(base + [f"sens_at_fdr_{k}", v, "", "", "", DATE, f"h_cath/records/eval_{tag}.json"])
for k in (1000, 2000):   # our CATH runs (WCCN Stage 1, K1 1000 / 2000) paired against Foldseek-GPU on the same topology draws
    p = f"{O}/cath_ours_k{k}_vs_fsgpu.json"
    if not os.path.exists(p): continue
    d = json.load(open(p)); base = ["CATH S40 (1,000 q)", "ours", "engine v5, WCCN Stage 1", f"fe5_cath_k{k}_wccn (K1 {k})"]
    for lv in ("S35", "Homology", "Topology"):
        e = d["excl"].get(f"{lv}_roc5")
        if e: rows.append(base + [f"ROC5_excl_{lv}", e["value"], e["ci_lo"], e["ci_hi"], "A40 GPU 6", DATE, p])
    for ref, dd in d.get("paired", {}).items():
        for lv in ("Homology", "Topology"):
            rows.append(base + [f"diff_vs[{os.path.basename(ref)[:-4]}]_{lv}", dd[lv]["diff"], dd[lv]["ci_lo"], dd[lv]["ci_hi"], "", DATE, p])
os.makedirs(W + "/phase0/paper_rows", exist_ok=True)
with open(W + "/phase0/paper_rows/tab2_head_to_head.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(H); w.writerows(rows)
print(len(rows), "rows")
