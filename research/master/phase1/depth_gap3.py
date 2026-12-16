"""Scoring side of the depth gap: for truth neighbours found by Foldseek exhaustive (top 1000) and missed by the union
pipeline (WCCN 10k + k-mer 10k -> SW/sqrt(min L) top 1000 -> 3D) although they were among its 20k candidates, where do
they rank by our stage-2 score (SW/sqrt(min L)) and by Foldseek's k-mer prefilter score, and what is their SW per query
residue? Also: how many truth neighbours in total would a 3D rescoring of the top 2k / 3k / 5k by SW/sqrt(min L) reach.
usage: depth_gap3.py OUT.json"""
import sys, json, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"
names = V.scope_names(); qsel = np.load(W + "/phase1/contam/dump50k.sum0.5-wccn0.1+csls@500000.npz")["qsel"]; qn = [names[q] for q in qsel]; qs = set(qn)
L = {}; k2n = {}
for l in open(W + "/scratch/fsg_500000/m.lookup"): k, n, _ = l.split("\t"); k2n[k] = n.replace(".pdb", "")
for l in open(W + "/scratch/fsg_500000/m.index"): k, _, ln = l.split("\t"); L[k2n[k]] = int(ln) - 2
truth = {q: set() for q in qn}
for l in open(SH + "/p8s_500000/dense_truth50k.tsv"):
    p = l.split("\t")
    if float(p[4]) >= 0.5 and p[1] != p[0]: truth[p[0]].add(p[1])
SW = {}
for part in ("afdb", "scope"):
    for l in open(f"{SH}/p1f2/u20_wccn10k_km10k@500000_K20000_{part}.swall.tsv"):
        p = l.split("\t")
        if p[0] != p[1]: SW.setdefault(p[0], {})[p[1]] = float(p[2])
FE = {}
for l in open(SH + "/fs_fixed/fs_exh_500000.tsv"):
    p = l.split("\t"); FE.setdefault(p[0].replace(".pdb", ""), []).append((float(p[2]), p[1].replace(".pdb", "")))
rk_swn, rk_raw, swpr, deep = [], [], [], {2000: [], 3000: [], 5000: [], 1000: [], 20000: []}
for q in qn:
    s = SW.get(q, {}); ts = list(s); x = np.array([s[t] / np.sqrt(min(L.get(q, 1), L.get(t, 1))) for t in ts]); r = np.empty(len(ts), int); r[np.argsort(-x)] = np.arange(len(ts))
    R = dict(zip(ts, r)); fe = set(t for _, t in sorted(FE.get(q, []), reverse=True)[:1000]) & truth[q]
    for t in fe:
        if t in R and R[t] >= 1000: rk_swn.append(R[t]); swpr.append(s[t] / L.get(q, 1))
    for b in deep: deep[b].append(sum(1 for t in truth[q] if t in R and R[t] < b))
rk = np.array(rk_swn)
res = {"n_missed_in_candidates": len(rk), "swn_rank_quantiles": {str(p): float(np.percentile(rk, p)) for p in (10, 25, 50, 75, 90)},
       "frac_swn_rank_lt_2000": float(np.mean(rk < 2000)), "frac_lt_3000": float(np.mean(rk < 3000)), "frac_lt_5000": float(np.mean(rk < 5000)),
       "sw_per_query_residue_median_missed": float(np.median(swpr)),
       "mean_truth_reachable_with_3D_on_top_b": {str(b): float(np.mean(v)) for b, v in deep.items()}}
print(json.dumps(res, indent=1)); json.dump(res, open(out, "w"), indent=1)
