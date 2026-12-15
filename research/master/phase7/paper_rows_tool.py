"""Paper rows for the final tool (phase 7, WCCN default, engine v6): per mode, engine ms/query of 3 runs on GPU 6 alone,
TEST ROC5 (exclusive) with fold-bootstrap CIs and paired differences vs the summed-vector tool and vs stock 0p K1000,
cross-fitted all-query ROC5 (phase 4), and held-out CATH S40 for the WCCN Stage 1 (K 1000 / 2000).
Output phase7/paper_rows/tab10_tool_modes.csv. usage: paper_rows_tool.py (CPU, a few minutes)"""
import csv, json, sys
W = "/home/noahh/frontier_testbed/zerop_master"; sys.path.insert(0, W + "/bin"); import zeval
R = "/dev/shm/zerop_master/runs"; H = ["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"]
A40 = "NVIDIA A40 (gpu-m1 GPU 6, alone)"; LV = ("family", "superfamily", "fold"); rows = []
K = dict(fast=500, default=1000, sensitive=2000)
E = zeval.scope_evaluator("test")
ref_sum = {m: E.eval_tsv(f"{R}/fe5_all_k{k}_sxcs_g35_tmf_fz1.tsv") for m, k in K.items()}   # summed-vector Stage 1 + final-z3, same K (phase 4)
ref_0p = E.eval_tsv(f"{R}/up_gpu_all_k1000_r3d1_aa1.4_1.tsv")
for m, k in K.items():
    tag = f"toolw_{m}"; v = "zerop_fe.py --metric wccn, engine v6 (--final-z3 1 with original z3 vectors)"
    ts = [json.load(open(f"{W}/phase7/toolw2_{m}.timing.json"))["ms_per_query"]] + [json.load(open(f"{W}/phase8/reps_gpu6/toolw_{m}_r{i}.timing.json"))["ms_per_query"] for i in (2, 3)]
    for i, t in enumerate(ts, 1):
        rows.append(["SCOPe40 all (11,211 q)", "ours (tool)", v, f"{tag} (K{k})", f"engine_ms_per_query_run{i}", t, "", "", A40, "2026-12-15", f"phase7/toolw2_{m}.timing.json; phase8/reps_gpu6"])
    r = E.eval_tsv(f"{R}/toolw2_{m}.tsv")
    for lv in LV:
        val, lo, hi = E.bootstrap_ci(r, "excl", lv)
        rows.append(["SCOPe40 TEST (7,814 q)", "ours (tool)", v, f"{tag} (K{k})", f"roc5_excl_{lv}", val, lo, hi, A40, "2026-12-15", f"runs/toolw2_{m}.tsv"])
        for nm, ref in (("sum_finalz3_same_K", ref_sum[m]), ("0p_default_K1000", ref_0p)):
            d, dlo, dhi = E.paired_bootstrap(r, ref, "excl", lv)
            rows.append(["SCOPe40 TEST (7,814 q)", "ours (tool)", v, f"{tag} (K{k})", f"diff_vs_{nm}_{lv}", d, dlo, dhi, A40, "2026-12-15", ""])
    x = open(f"{W}/phase4/fe5_all_k{k}_wccn0.1xfit_cs0.5_g35_tmf_fzoff.eval.txt").read().split("\n")[0].split()[3].split("/")
    for lv, s in zip(LV, x):
        rows.append(["SCOPe40 all (11,211 q), 2-fold cross-fitted metric", "ours (tool)", v, f"{tag} (K{k})", f"roc5_excl_{lv}", float(s), "", "", A40, "2026-12-15", f"phase4/fe5_all_k{k}_wccn0.1xfit_cs0.5_g35_tmf_fzoff.eval.txt"])
for k in (1000, 2000):
    d = json.load(open(f"{W}/phase2/cath_runs/eval_fe5_cath_k{k}_wccn_cs0.5_g35_tmf.json"))
    for lv in ("Homology", "Topology"):
        e = d["excl"][f"{lv}_roc5"]
        rows.append(["CATH S40 (1,000 q)", "ours (WCCN Stage 1, no final-z3)", "engine v5", f"fe5_cath_k{k}_wccn", f"roc5_excl_{lv}", e["value"], e["ci_lo"], e["ci_hi"], "", "2026-12-15", f"phase2/cath_runs/eval_fe5_cath_k{k}_wccn_cs0.5_g35_tmf.json"])
    for ref, dd in d.get("paired", {}).items():
        nm = ref.split("/")[-1].replace(".tsv", "")
        for lv in ("Homology", "Topology"):
            rows.append(["CATH S40 (1,000 q)", "ours (WCCN Stage 1, no final-z3)", "engine v5", f"fe5_cath_k{k}_wccn", f"diff_vs_{nm}_{lv}", dd[lv]["diff"], dd[lv]["ci_lo"], dd[lv]["ci_hi"], "", "2026-12-15", ""])
with open(W + "/phase7/paper_rows/tab10_tool_modes.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(H); w.writerows(rows)
print(len(rows), "rows")
