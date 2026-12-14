"""Markdown table from runs/*.json (+ halves, timing). Storage per row in B/res at SCOPe mean L=174."""
import json, glob, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = HERE + "/runs/"
L = 11211 and 174.0
COORD = {"stock": None, "sph0.3": 6.724 / 8, "sph0.45": 5.762 / 8}   # logs_s3enc.txt measured bits/res
ORDER = ["stock_ref", "a_stock_csls1k_gate", "a2_stock_csls2k_g43", "b_sph03_csls1k_g43", "c_sph03_aa0_csls1k_g43",
         "d_sph03_csls2k_g43", "d_sph03_aa0_csls2k_g43", "d_sph03_csls2k_g52", "d_sph03_aa0_csls2k_g52", "e_sph045_aa0_csls1k_g43"]
rows = []
print("| row | coords | aa | K | gate | ROC5 fam/sf/fold (2000) | sens@FDR1/5/10 | half B ROC5 | half B sens | CPU-s | 3D calls | B/res (fp16 S1) | B/res (32 B S1) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for t in ORDER:
    if not os.path.exists(R + t + ".json"):
        continue
    r = json.load(open(R + t + ".json")); m = r["metrics"]; c = r["cmd"]
    if not os.path.exists(R + t + ".tsv.halves.json"):
        subprocess.run([sys.executable, HERE + "/halves.py", R + t + ".tsv"], check=True, capture_output=True)
    hb = json.load(open(R + t + ".tsv.halves.json"))["B"]
    tj = json.load(open(R + t + ".timing.json"))
    db = "sph0.45" if "sph0.45" in c else ("sph0.3" if "sph0.3" in c else "stock")
    aa0 = c.endswith("--aa-weight 0")
    K = "stock 1000" if "--cands-tsv" not in c else ("CSLS 2000" if "K2000" in c else "CSLS 1000")
    gate = c.split("--gate-thresh ")[1].split()[0] if "--gate-enable" in c else "off"
    frac = tj["total_3d_calls"] / tj["total_pairs"]
    cb = COORD[db]
    if cb is None:
        st = 6.0 + 1.0; cs = "int16 delta 6.0 (upstream plan)"; aas = "1.0"
    else:
        st = cb + (0 if aa0 else 0.53); cs = "%.3f" % cb; aas = "0" if aa0 else "0.53"
    csls = "--cands-tsv" in c
    s16 = st + 1024 / L + (2 / L if csls else 0); s32 = st + 32 / L + (2 / L if csls else 0)
    f3 = lambda x: "%.3f/%.3f/%.3f" % x
    print(f"| {t} | {cs} | {aas} | {K} | {gate} | {f3((m['family']['roc5'], m['superfamily']['roc5'], m['fold']['roc5']))} | "
          f"{f3((m['sens_at_fdr1'], m['sens_at_fdr5'], m['sens_at_fdr10']))} | {f3((hb['family']['roc5'], hb['superfamily']['roc5'], hb['fold']['roc5']))} | "
          f"{f3((hb['sens_at_fdr1'], hb['sens_at_fdr5'], hb['sens_at_fdr10']))} | {r['cpu']:.0f} | {100*frac:.1f}% | {s16:.2f} | {s32:.2f} |")
