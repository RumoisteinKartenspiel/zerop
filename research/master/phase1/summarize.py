"""Markdown tables of phase-1 recall results (scale_recall*.json, contam/*.json)."""
import json, glob, os
B = "/home/noahh/frontier_testbed/zerop_master/phase1/"
for f in ("scale_recall.json", "scale_recall_big.json"):
    if not os.path.exists(B + f): continue
    d = json.load(open(B + f)); bud = d["budgets"]
    print(f"\n### {f} (TEST queries n={d['n_queries']}; recall of exclusive SCOPe positives; budgets {bud})\n")
    print("| method | N db | B/entry | " + " | ".join(f"fam/sf/fold @{b}" for b in bud) + " |")
    print("|---|---|---|" + "---|" * len(bud))
    runs = sorted(d["runs"].values(), key=lambda r: (r["method"], r["n_db"]))
    for r in runs:
        rc = r["recall"]
        print(f"| {r['method']} | {r['n_db']:,} | {r['bytes_per_entry']} | " + " | ".join(
            f"{rc['family'][i]:.3f}/{rc['superfamily'][i]:.3f}/{rc['fold'][i]:.3f}" for i in range(len(bud))) + " |")
for f in sorted(glob.glob(B + "contam/contam_*.json")):
    d = json.load(open(f)); print(f"\n### {os.path.basename(f)}: budgets {d['budgets']}")
    for k in ("tm0.5", "tm0.6"):
        if k in d: print(k, json.dumps(d[k]))
