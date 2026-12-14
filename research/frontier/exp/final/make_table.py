"""make_table.py -> table.md from runs/*.json. Storage: coords (logs_s3enc) + aa 0.53 + (Stage-1 bits + 2 B r_t)/L."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
COORD = {"sph0.3": 0.841, "sph0.45": 0.720}
rows = [  # tag, label, db, aa kept, stage-1 bytes/entry
    ("r1_sph03_itq256", "1 sph0.3, aa, ITQ-256+CSLS, K=1000", "sph0.3", 1, 32),
    ("r2_sph03_itq511", "2 sph0.3, aa, ITQ-511+CSLS, K=1000", "sph0.3", 1, 64),
    ("r3_sph03_two_K300", "3 as 2 + two-step hist (M=3000), K=300", "sph0.3", 1, 64),
    ("r3_sph03_two_K1000", "3 as 2 + two-step hist (M=3000), K=1000", "sph0.3", 1, 64),
    ("r4_sph03_itq256_aa0", "4 = 1, aa-weight 0", "sph0.3", 0, 32),
    ("r4_sph03_itq256_aa0_nocb", "4 = 1, aa-weight 0, comp-bias off", "sph0.3", 0, 32),
    ("r4_sph03_itq511_aa0", "4 = 2, aa-weight 0", "sph0.3", 0, 64),
    ("r4_sph03_two_K300_aa0", "4 = 3 K=300, aa-weight 0", "sph0.3", 0, 64),
    ("r4_sph03_two_K1000_aa0", "4 = 3 K=1000, aa-weight 0", "sph0.3", 0, 64),
    ("r5_sph045_two_K1000", "5 sph0.45, aa, two-step, K=1000", "sph0.45", 1, 64),
    ("r5_sph045_two_K1000_aa0", "5 sph0.45, aa-weight 0, two-step, K=1000", "sph0.45", 0, 64),
    ("r5_sph045_two_K300", "5 sph0.45, aa, two-step, K=300", "sph0.45", 1, 64),
    ("r6_stock", "6 stock (engine Stage-1 fp16, K=1000, no gate)", "stock", 1, 1024),
]
f3 = lambda m: "%.3f/%.3f/%.3f" % (m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"])
s3 = lambda m: "%.3f/%.3f/%.3f" % (m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"])
out = ["| row | ROC5 fam/sf/fold (2000 q) | sens@FDR 1/5/10 | half B ROC5 | half B sens@FDR | CPU-s | 3D frac | overlap w/ stock top-1000 (mean/min) | B/res L=174 | B/res L=268 |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for tag, lab, db, aa, s1 in rows:
    p = HERE / "runs" / f"{tag}.json"
    if not p.exists():
        out.append(f"| {lab} | not run | | | | | | | | |"); continue
    r = json.loads(p.read_text())
    if db == "stock":
        b174 = b268 = "6+1+1024/L: %.2f / %.2f" % (7 + 1024 / 174, 7 + 1024 / 268)
    else:
        c = COORD[db] + 0.53 * aa
        b174, b268 = "%.3f" % (c + (s1 + 2) / 174), "%.3f" % (c + (s1 + 2) / 268)
    ov = "%.3f/%.3f" % tuple(r["overlap_stock_top1000"]) if r["overlap_stock_top1000"] else "1 (is stock)"
    out.append(f"| {lab} | {f3(r['sub'])} | {s3(r['sub'])} | {f3(r['B'])} | {s3(r['B'])} | {r['cpu']:.0f} | {r['gate_frac_3d']:.3f} | {ov} | {b174} | {b268} |")
(HERE / "table.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
