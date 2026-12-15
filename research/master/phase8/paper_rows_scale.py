"""Paper rows for phase 8: (a) CPU 16-thread timings + TEST ROC5 of our pipeline vs stock 0p (tab8_cpu16.csv);
(b) end-to-end recall at 0.5 M / 7.5 M AFDB distractors, ours vs 0p vs Foldseek, same 300 TEST queries (tab9_scale_tools.csv).
usage: paper_rows_scale.py   (CPU; evaluates the timed hit TSVs with zeval, ~1 min each)"""
import csv, glob, json, os, sys
W = "/home/noahh/frontier_testbed/zerop_master"; sys.path.insert(0, W + "/bin"); import zeval
OUT = W + "/phase8/paper_rows"; H = ["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"]
rows = []; LV = ("family", "superfamily", "fold")
load = [float(l.split()[1]) for l in open(W + "/phase8/runs/machine_load.txt")]
hw = f"16 CPU threads (AVX2), shared machine, 1-min load {min(load):.1f}-{max(load):.1f}/192"
st1 = float(open(W + "/phase8/runs/stage1_cpu_time.txt").read().split()[0])
E = zeval.scope_evaluator("test")
for k in (500, 1000, 2000):
    tag = f"cpu16_ours_k{k}_sxcs_g35_tmf"; ws = [json.load(open(f"{W}/phase8/runs/{tag}_{i}.json"))["wall_s"] for i in (1, 2)]
    for i, w in enumerate(ws, 1):
        rows.append(["SCOPe40 all (11,211 q)", "ours (CPU)", "", tag, f"ms_per_query_rep{i}", (w + st1) / 11211 * 1000, "", "", hw, "2026-12-15", f"phase8/runs/{tag}_{i}.json"])
    r = E.eval_tsv(f"/dev/shm/zerop_master/runs/{tag}_1.tsv")
    for lv in LV:
        v, lo, hi = E.bootstrap_ci(r, "excl", lv)
        rows.append(["SCOPe40 TEST", "ours (CPU)", "", tag, f"roc5_excl_{lv}", v, lo, hi, hw, "2026-12-15", f"phase8/runs/{tag}_1.json"])
for f in sorted(glob.glob(W + "/phase0/runs/up_cpu16_all_k*_1.json")):
    d = json.load(open(f)); tag = os.path.basename(f)[:-7]; w2 = json.load(open(f.replace("_1.json", "_2.json")))["wall_s"]
    for i, w in enumerate((d["wall_s"], w2), 1):
        rows.append(["SCOPe40 all (11,211 q)", "0p stock (CPU)", "", tag, f"ms_per_query_rep{i}", w / 11211 * 1000, "", "", "16 CPU threads (AVX2), shared machine", "2026-12-15", f"phase0/runs/{tag}_{i}.json"])
    for lv in LV:
        rows.append(["SCOPe40 TEST", "0p stock (CPU)", "", tag, f"roc5_excl_{lv}", d["zeval_test"]["summary"]["excl"][lv]["roc5"], "", "", "", "2026-12-15", f"phase0/runs/{tag}_1.json"])
with open(OUT + "/tab8_cpu16.csv", "w", newline="") as fh: w = csv.writer(fh); w.writerow(H); w.writerows(rows)
rows = []
for n, lab in (("500000", "0.5 M"), ("all", "7.5 M")):
    bm = f"SCOPe40 TEST (300 q) + AFDB {lab}"
    for t, meth in (("t0", "0p Stage 1 (t0) + 0p"), ("sum0.5+csls", "ours")):
        d = json.load(open(f"{W}/phase1/contam/final_{t}@{n}.json"))
        for lv in LV:
            for b, v in zip(d["B"], d["by_K"]["1000"][lv]):
                rows.append([bm, meth, "", f"{t}@{n} K1000", f"final_recall_{lv}@{b}", v, "", "", "A40 (GPU 6)", "2026-12-15", f"phase1/contam/final_{t}@{n}.json"])
    for f in sorted(glob.glob(f"{W}/phase8/fs_scale/fs_*_{n}.json")):
        mode = os.path.basename(f).split("_")[1]; d = json.load(open(f)); tm = json.load(open(f.replace(".json", ".time.json")))
        for lv in LV:
            for b, v in zip(d["budgets"], d["recall"][lv]):
                rows.append([bm, f"Foldseek {mode}", "d609cff", f"fs_{mode}_{n}", f"final_recall_{lv}@{b}", v, "", "", "16 CPU threads, shared", "2026-12-15", f"phase8/fs_scale/{os.path.basename(f)}"])
        rows.append([bm, f"Foldseek {mode}", "d609cff", f"fs_{mode}_{n}", "ms_per_query", tm["wall_s"] / 300 * 1000, "", "", f"16 CPU threads, load {tm['load']}", "2026-12-15", f"phase8/fs_scale/{os.path.basename(f)}"])
with open(OUT + "/tab9_scale_tools.csv", "w", newline="") as fh: w = csv.writer(fh); w.writerow(H); w.writerows(rows)
print("wrote", OUT)
