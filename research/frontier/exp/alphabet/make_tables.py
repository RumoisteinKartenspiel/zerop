"""Collect results/*.json and rates.*.json into markdown tables (printed)."""
import json, glob, sys
from pathlib import Path
EXP = Path(__file__).resolve().parent
rates = json.loads((EXP / "rates.all.json").read_text()) if (EXP / "rates.all.json").exists() else {}


def f3(m):
    return "%.3f / %.3f / %.3f" % (m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"])


def row(r, md):
    return f3(r[md]) if md in r else "-"


rows = []
for p in sorted(glob.glob(str(EXP / "results" / "*.json"))):
    if "timing_" in p:
        continue
    r = json.loads(Path(p).read_text()); cb = r.get("codebook", "?")
    rt = rates.get(cb, {}).get("summary", {})
    rows.append((r["name"], rt, r))

modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["asym_r0", "sym_r0", "asym_r1", "sym_r1"]
print("| run | log2K | H0 | H2 | " + " | ".join(modes) + " |")
print("|---|---|---|---|" + "---|" * len(modes))
for name, rt, r in rows:
    lk = "%.1f" % rt["log2K_total"] if rt else "-"
    h0 = "%.2f" % rt["code_H0"] if rt else "-"; h2 = "%.2f" % rt["code_H2"] if rt else "-"
    print(f"| {name} | {lk} | {h0} | {h2} | " + " | ".join(row(r, m) for m in modes) + " |")

if len(sys.argv) > 2 and sys.argv[2] == "B":   # generalization: B-half queries
    print("\n| run | " + " | ".join(m + ":B" for m in modes) + " |")
    print("|---|" + "---|" * len(modes))
    for name, rt, r in rows:
        print(f"| {name} | " + " | ".join(row(r, m + ":B") for m in modes) + " |")
