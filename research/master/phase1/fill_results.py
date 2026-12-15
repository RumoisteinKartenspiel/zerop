"""Fill the tables of research/master/phase1/RESULTS.md from the JSON outputs (rerunnable)."""
import json, os, glob, subprocess
B = "/home/noahh/frontier_testbed/zerop_master/phase1/"; R = "/home/noahh/zerop/research/master/phase1/RESULTS.md"
f3 = lambda r, i: f"{r['family'][i]:.3f}/{r['superfamily'][i]:.3f}/{r['fold'][i]:.3f}"
d = json.load(open(B + "scale_recall.json")); bud = d["budgets"]; i1, i5 = bud.index(1000), bud.index(5000)
rows = ["| design | B/entry | N (entries) | recall @1000 | recall @5000 |", "|---|---|---|---|---|"]
for r in sorted(d["runs"].values(), key=lambda r: (r["method"], r["n_db"])):
    nm = r["method"] + (" (AFDB-Clusters reps)" if r["size"] == "clusters" else "")
    rows.append(f"| {nm} | {r['bytes_per_entry']} | {r['n_db']:,} | {f3(r['recall'], i1)} | {f3(r['recall'], i5)} |")
t1b = "\n".join(rows)
if os.path.exists(B + "scale_recall_big.json"):
    d2 = json.load(open(B + "scale_recall_big.json")); b2 = d2["budgets"]
    rows = ["", "Large budgets (`scale_recall_big.json`):", "", "| design | N | " + " | ".join(f"@{b}" for b in b2) + " |", "|---|---|" + "---|" * len(b2)]
    for r in sorted(d2["runs"].values(), key=lambda r: (r["method"], r["n_db"])):
        rows.append(f"| {r['method']} | {r['n_db']:,} | " + " | ".join(f3(r["recall"], i) for i in range(len(b2))) + " |")
    t1b += "\n" + "\n".join(rows)
ex = subprocess.run(["python3", B + "extrap.py", B + "scale_recall.json"], capture_output=True, text=True).stdout
keep = [l for l in ex.splitlines() if l.startswith("|") and ("| 1000 |" in l or "| 5000 |" in l or l.startswith("| method") or l.startswith("|---"))
        and (l.startswith("| method") or l.startswith("|---") or l.split("|")[1].strip() in ("t0", "sum0.5+csls", "sum0.5-itq512a+csls", "sum0.5-pca128i8+csls"))]
tex = "\n".join(keep)
rows = ["| Stage 1 | N | AFDB entries in top 1000 with TM ≥ 0.5 | recall @100 / @1000 / @5000 plain | same, likely homologs removed |", "|---|---|---|---|---|"]
for f in sorted(glob.glob(B + "contam/contam_*.json")):
    c = json.load(open(f)); x = c["tm0.5"]; bb = c["budgets"]
    for lv in ("family", "superfamily", "fold"):
        pl = " / ".join(f"{x['plain'][lv][bb.index(b)]:.3f}" for b in (100, 1000, 5000)); co = " / ".join(f"{x['homologs_removed'][lv][bb.index(b)]:.3f}" for b in (100, 1000, 5000))
        rows.append(f"| {c['tag'].replace('dump.', '')} {lv} | | {x['frac_afdb_in_top1000_likely_homolog']:.1%} | {pl} | {co} |")
for f in sorted(glob.glob(B + "contam/final_*.json")):
    c = json.load(open(f)); rows.append("")
    rows.append(f"End to end, `{c['tag']}` (shortlist K, then 0p alignment + 3D rescoring; recall in the final top 100 / 300 / 1000):")
    for K, v in c["by_K"].items(): rows.append(f"- K = {K}: " + "; ".join(f"{lv} " + " / ".join(f"{x:.3f}" for x in v[lv]) for lv in v))
t1c = "\n".join(rows)
t2 = "pending"
if os.path.exists(B + "scale_recall_2lvl.json"):
    d3 = json.load(open(B + "scale_recall_2lvl.json")); b3 = d3["budgets"]; j1 = b3.index(1000)
    t2 = "\n\n| two-level design | index B/entry | N | rerank M | recall @1000 |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {r['method']} | {r['bytes_per_entry']} | {r['n_db']:,} | {r.get('rerank_M','')} | {f3(r['recall'], j1)} |" for r in sorted(d3["runs"].values(), key=lambda r: (r["method"], r["n_db"])))
s = open(R).read()
import re
for key, val in (("TABLE_1B", t1b), ("TABLE_EXTRAP", tex), ("TABLE_1C", t1c), ("TABLE_2LVL", t2)):
    s = re.sub(rf"<!--{key}-->.*?<!--/{key}-->", f"<!--{key}-->\n{val}\n<!--/{key}-->", s, flags=re.S) if f"<!--{key}-->" in s else s.replace(key, f"<!--{key}-->\n{val}\n<!--/{key}-->")
open(R, "w").write(s); print("filled")
