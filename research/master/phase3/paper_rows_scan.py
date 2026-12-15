"""Paper rows: Stage-1 scan time per query measured at 55 M entries (phase3/s1_scan_54M.json) -> phase3/paper_rows/tab11_scan55M.csv"""
import csv, json
W = "/home/noahh/frontier_testbed/zerop_master"; d = json.load(open(W + "/phase3/s1_scan_54M.json"))
H = ["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"]
desc = {"bits512": "512-bit sign codes (64 B/entry), on device", "pca128": "128-D vectors (128 B int8 code stand-in), on device",
        "fp16": "768-D fp16 (1,536 B/entry), streamed from host RAM"}
rows = []
for k, v in d.items():
    m = desc[k.split("_")[0]]
    rows.append(["Stage-1 scan, 55 M entries (5 M AFDB vectors x 11)", m, "", k, "ms_per_query_best_of_reps", v["ms_per_query"], "", "", "NVIDIA A40 (GPU 6, alone)", "2026-12-15", "phase3/s1_scan_54M.json"])
    rows.append(["Stage-1 scan, 55 M entries (5 M AFDB vectors x 11)", m, "", k, "query_batch", v["B"], "", "", "", "2026-12-15", ""])
with open(W + "/phase3/paper_rows/tab11_scan55M.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(H); w.writerows(rows)
print(len(rows))
