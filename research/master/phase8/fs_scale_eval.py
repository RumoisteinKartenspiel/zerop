"""Recall of exclusive SCOPe positives within the top B of Foldseek's final hit list (ranked by bits), for the 300
phase-1c TEST queries searched against SCOPe40 + AFDB subset. usage: fs_scale_eval.py HITS.tsv QUERY_NAMES OUT.json"""
import sys, json, numpy as np
hits, qn, out = sys.argv[1:4]
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
uni = set(open("/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_all.txt").read().split())
qs = open(qn).read().split(); BUD = [100, 300, 1000]
H = {}
for l in open(hits):
    p = l.split("\t"); q = p[0].replace(".pdb", ""); t = p[1].replace(".pdb", "")
    H.setdefault(q, []).append((float(p[2]), t))
def lv(q, t):
    a, b = lab[q].split("."), lab.get(t, "x.x.x.x").split(".")
    if t not in uni or t == q: return None
    if a == b: return "family"
    if a[:3] == b[:3]: return "superfamily"
    if a[:2] == b[:2]: return "fold"
    return None
npos = {}
for q in qs:
    for t in uni:
        if t == q: continue
        k = lv(q, t)
        if k: npos[(q, k)] = npos.get((q, k), 0) + 1
res = {}
for k in ("family", "superfamily", "fold"):
    r = {b: [] for b in BUD}
    for q in qs:
        n = npos.get((q, k), 0)
        if not n: continue
        lst = [t for _, t in sorted(H.get(q, []), key=lambda x: -x[0]) if t != q]
        flags = np.array([lv(q, t) == k for t in lst] + [False])
        cs = np.cumsum(flags)
        for b in BUD: r[b].append(cs[min(b, len(cs)) - 1] / n)
    res[k] = [float(np.mean(r[b])) for b in BUD]
n_afdb = np.mean([sum(1 for _, t in v[:1000] if t.startswith("AF-")) for v in H.values()]) if H else 0
json.dump({"budgets": BUD, "recall": res, "mean_hits": float(np.mean([len(v) for v in H.values()])), "mean_afdb_in_list": float(n_afdb)}, open(out, "w"), indent=1)
print(out, res)
