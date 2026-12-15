"""phase-1c contamination + end-to-end rows -> phase1/paper_rows/tab7_scale_contam.csv"""
import json, glob, csv
B = "/home/noahh/frontier_testbed/zerop_master/phase1/contam/"
cols = ["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"]
w = csv.DictWriter(open("/home/noahh/frontier_testbed/zerop_master/phase1/paper_rows/tab7_scale_contam.csv", "w", newline=""), cols); w.writeheader()
for f in sorted(glob.glob(B + "contam_*.json")):
    c = json.load(open(f)); tag = c["tag"].replace("dump.", ""); m, n = tag.split("@")
    base = dict(benchmark=f"SCOPe40 TEST (300 q) + AFDB {n}", method="0p t0" if m == "t0" else "ours sum+CSLS", setting=tag, date="2026-12-15", run_record=f.split("/")[-1])
    x = c["tm0.5"]; w.writerow(dict(base, metric="frac_afdb_homolog_top1000", value=x["frac_afdb_in_top1000_likely_homolog"]))
    for kind in ("plain", "homologs_removed"):
        for lv, v in x[kind].items():
            for b, val in zip(c["budgets"], v): w.writerow(dict(base, metric=f"stage1_recall_{kind}_{lv}@{b}", value=val))
for f in sorted(glob.glob(B + "final_*.json")):
    c = json.load(open(f)); tag = c["tag"]; m, n = tag.split("@")
    base = dict(benchmark=f"SCOPe40 TEST (300 q) + AFDB {n}", method="0p t0" if m == "t0" else "ours sum+CSLS", setting=tag, date="2026-12-15", run_record=f.split("/")[-1])
    for K, d in c["by_K"].items():
        for lv, v in d.items():
            for b, val in zip(c["B"], v): w.writerow(dict(base, metric=f"final_recall_K{K}_{lv}@{b}", value=val))
print("ok")
