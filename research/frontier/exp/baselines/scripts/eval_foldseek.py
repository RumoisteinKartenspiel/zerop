"""Evaluate Foldseek m8 output with the frontier harness. usage: eval_foldseek.py M8 SCORE_COL_NAME COLS(comma)
Self hits removed; names without .pdb; hits ranked by the chosen column (higher = better; evalue -> -log)."""
import sys, json, math
sys.path.insert(0, "$TESTBED/harness")
import frontier as H
m8, col, cols = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
ci = cols.index(col); hits = {}
for line in open(m8):
    f = line.rstrip("\n").split("\t"); q = f[0].removesuffix(".pdb"); t = f[1].removesuffix(".pdb")
    if q == t: continue
    v = float(f[ci])
    if col == "evalue": v = -math.log10(max(v, 1e-300))
    hits.setdefault(q, []).append((t, v))
m = H.evaluate_hits(hits, "sub")
print(m8, col, H.short(m), "n_hits/query %.0f" % (sum(map(len, hits.values())) / 2000))
print(json.dumps(m))
