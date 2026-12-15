"""Phase 1: extrapolate Stage-1 recall to 54 M entries. For each method and budget, least-squares fit of
recall = a + b * log10(N_db) over the AFDB sizes (>= 500k entries), evaluated at 54 M. Also the equivalent
'budget fraction' view: recall at budget B and size N vs recall at budget B*N0/N and size N0 (scale invariance check).
usage: extrap.py [scale_recall.json ...] -> markdown on stdout and extrap.json"""
import json, sys, numpy as np
B = "/home/noahh/frontier_testbed/zerop_master/phase1/"
files = sys.argv[1:] or [B + "scale_recall.json"]
out = {}
for f in files:
    d = json.load(open(f)); bud = d["budgets"]; runs = d["runs"]
    meths = sorted({r["method"] for r in runs.values()})
    print(f"\n### {f.split('/')[-1]}: recall vs log10(N), extrapolated to 54 M (fit over N >= 0.5 M)\n")
    print("| method | budget | level | " + " | ".join(["N (M): recall"]) + " | slope per x10 | @54 M |\n|---|---|---|---|---|---|")
    for m in meths:
        rr = sorted([r for r in runs.values() if r["method"] == m and r["n_db"] >= 500_000 and r["size"] != "clusters"], key=lambda r: r["n_db"])
        if len(rr) < 2: continue
        x = np.log10([r["n_db"] for r in rr])
        for bi, b in enumerate(bud):
            for lv in ("family", "superfamily", "fold"):
                y = np.array([r["recall"][lv][bi] for r in rr]); A = np.vstack([np.ones_like(x), x]).T
                (a0, a1), *_ = np.linalg.lstsq(A, y, rcond=None); e = float(np.clip(a0 + a1 * np.log10(54e6), 0, 1))
                out[f"{m}|{b}|{lv}"] = dict(n=[r["n_db"] for r in rr], recall=y.tolist(), slope_per_decade=float(a1), at54M=e)
                print(f"| {m} | {b} | {lv} | " + ", ".join(f"{r['n_db']/1e6:.1f}: {v:.3f}" for r, v in zip(rr, y)) + f" | {a1:+.3f} | {e:.3f} |")
json.dump(out, open(B + "extrap.json", "w"), indent=1)
