"""Pair list for the independent (Foldseek TM-align) truth: for a random subsample of set-A queries, all targets in the
top 1000 of ours (gp10k, km10k) and Foldseek exhaustive at the given size. Writes prefilter TSVs (qkey tkey 0 0) for
SCOPe targets (vs fs_scope/db) and AFDB targets (vs full afdb50 fsdb). usage: indep_prep.py SIZE(0.5M|7.5M) NQ OUTDIR"""
import sys, os, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
size, nq, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True)
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"
names = V.scope_names(); qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]; QN = [names[i] for i in qsel]
rng = np.random.default_rng(12345); sub = sorted(rng.choice(QN, nq, replace=False)) if nq < len(QN) else sorted(QN); SS = set(sub)
if size == "0.5M":
    F = {"ours_gp10k": ([SH + f"/p1f2/u20_wccn10k_gp10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
         "ours_km10k": ([SH + f"/p1f2/u20_wccn10k_km10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
         "fs_exh": ([SH + "/fs_fixed/fs_exh_500000.tsv"], True)}
else:
    F = {"ours_gp10k": ([SH + f"/p1u5/dump50k.u20_wccn10k_gp10k@all_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
         "ours_km10k": ([SH + f"/p1u5/dump50k.u20_wccn10k_km10k@all_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
         "fs_exh": ([SH + "/fs_scale/fs_exh_all.tsv"], True)}
pairs = set()
for m, (fs, strip) in F.items():
    H = {}
    for f in fs:
        for l in open(f):
            p = l.split("\t"); q, t = p[0], p[1]
            if strip: q, t = q.replace(".pdb", ""), t.replace(".pdb", "")
            if q in SS and q != t: H.setdefault(q, []).append((float(p[2]), t))
    for q, v in H.items():
        v.sort(key=lambda x: -x[0]); seen = []
        for _, t in v:
            if t not in seen: seen.append(t)
            if len(seen) == 1000: break
        pairs |= {(q, t) for t in seen}
sk = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(SH + "/fs_scope/db.lookup")}
afn = {t for _, t in pairs if t.startswith("AF-")}; ak = {}
for l in open("/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t", 2)
    if n in afn: ak.setdefault(n, []).append(int(k))
amb = sum(len(v) > 1 for v in ak.values()); miss = len(afn - set(ak))
idx = set()
for l in open("/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50.index"):
    k = int(l.split("\t", 1)[0])
    idx.add(k)
akk = {n: [k for k in v if k in idx] for n, v in ak.items()}
amb2 = sum(len(v) != 1 for v in akk.values())
print(size, "queries", len(sub), "pairs", len(pairs), "AF names", len(afn), "missing in lookup", miss, "multi-key in lookup", amb, "not exactly one key in index", amb2)
with open(out + "/pref_scope.tsv", "w") as f:
    for q, t in sorted(pairs, key=lambda x: (sk[x[0]], x[1])):
        if not t.startswith("AF-"): f.write(f"{sk[q]}\t{sk[t]}\t0\t0\n")
with open(out + "/pref_afdb.tsv", "w") as f:
    for q, t in sorted(pairs, key=lambda x: (sk[x[0]], x[1])):
        if t.startswith("AF-") and len(akk.get(t, [])) == 1: f.write(f"{sk[q]}\t{akk[t][0]}\t0\t0\n")
open(out + "/queries.txt", "w").write("\n".join(sub) + "\n")
