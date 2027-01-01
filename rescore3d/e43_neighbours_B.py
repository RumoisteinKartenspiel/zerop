"""E43 (2027-01-01): share of the 100 nearest neighbours in the first 100 / 1,000 hits for the second query set (B), 7.5 M entries.
No exhaustive search of set B exists at this size, so the neighbours are the 100 entries of highest TM-score (TM-align, normalised by the query) among the pooled first 1,000 hits of five searches: this work, Foldseek-GPU
(default; 10,000 candidates) and zerop v2 (1,000; 10,000 candidates). Each tool adds its own hits to the pool. The same rule on set A shows how far it reproduces the values against the exhaustive pool.
Rule fixed before the numbers were seen. Writes paper/data/nm_neighbours_B.csv"""
import sys, csv, numpy as np
sys.argv = ["x"]; import e40_eval as Z
P = {"A": {"zerop v2, 1,000 candidates": Z.B + "/v2/scale/v2_diag_r3d_all.tsv", "zerop v2, 10,000 candidates": Z.B + "/v2/scale/v2_diag_r3d_k10k_all.tsv"}, "B": {"zerop v2, 1,000 candidates": Z.B + "/hb75/v2/v2_diag_r3d_B75.tsv", "zerop v2, 10,000 candidates": Z.B + "/hb75/v2/v2_diag_r3d_k10k_B75.tsv"}}
M = ["This work", "Foldseek-GPU, 10,000 candidates", "Foldseek-GPU, default", "zerop v2, 10,000 candidates", "zerop v2, 1,000 candidates"]
tm = Z.E.load_cache(); rows = []; miss = {}
def read(f, qs):
    H = {}
    for l in open(f):
        p = l.rstrip("\n").split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
        if q in qs and q != t: H.setdefault(q, {}).setdefault(t, float(p[2]))
    return {q: sorted(v, key=lambda t: -v[t])[:1000] for q, v in H.items()}
for s in "AB":
    C = Z.cached(s); L = {m: C[("method", m)] for m in M[:3]} | {m: read(f, set(Z.Q[s])) for m, f in P[s].items()}
    need = {(q, t) for R in L.values() for q, v in R.items() for t in v if t.startswith("AF-")}; todo = [p for p in need if p not in tm]; print(s, "pairs", len(need), "without TM-score", len(todo), {m: len(R) for m, R in L.items()}, flush=True)
    if todo: tm = Z.E.compute(set(todo), 40, "e43" + s)
    T = {q: {t for _, t in sorted((-tm[q, t][0], t) for t in {t for R in L.values() for t in R.get(q, []) if t.startswith("AF-")} if (q, t) in tm)[:100]} for q in Z.Q[s]}
    g = {(m, c): np.array([len(T[q] & set(L[m].get(q, [])[:c])) / 100 for q in Z.Q[s]]) for m in M for c in (100, 1000)}
    for m in M:
        r = ["first (Table 1)" if s == "A" else "second", m]
        for c in (100, 1000): r.append(f"{g[m, c].mean():.3f}")
        for c in (100, 1000): x = g[M[0], c] - g[m, c]; lo, hi = (Z.boot(s, x) if m != M[0] else (0, 0)); r.append("" if m == M[0] else f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if m == M[1]: x = g[M[0], 100]; y = g[m, 100]; print(s, "better / worse than Foldseek-GPU 10,000:", (x > y).sum(), (x < y).sum())
        rows.append(r); print(r, flush=True)
with open(Z.D + "nm_neighbours_B.csv", "w") as f: w = csv.writer(f); w.writerow(["query set", "method", "in top 100", "in top 1,000", "this work minus method, top 100", "top 1,000"]); w.writerows(rows)
