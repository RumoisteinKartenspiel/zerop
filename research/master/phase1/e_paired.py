"""E1/E2/E4 (owner-approved review 2026-12-16): paired comparisons on the 0p-TM structure truth at one scale, against
chosen baselines (Foldseek-GPU default / ms10k / -e inf, Foldseek exhaustive -e inf, ...). Truth is built from exhaustive
0p runs only (as truth5M_eval.py / holdB_eval.py; no pipeline list contributes):
  05A: SCOPe all-vs-all dense run + dense 0.5 M run (top 50,000)          queries: phase-1c TEST set A (300)
  05B: SCOPe dense run + hold-out B dense 0.5 M run                       queries: hold-out set B (300)
  5M : 05A truth + chunk1-9 exhaustive runs;  75M: + chunks 1-14          queries: set A
Lists: every middle2 output (<dir>/<tag>@<size>_K*_scope.r3d.tsv + _afdb) on the RAM disk and every Foldseek-style TSV
(query target score ...) of the scale (Foldseek, Foldseek-GPU, rerank baselines). Precision P@100/300/1000 with a fixed
denominator, paired differences A - B with 95 % CIs: per-query bootstrap and fold-cluster bootstrap (10,000 replicates,
clusters = SCOPe fold of the query; protocol C4).
usage: e_paired.py OUT.json SCALE(05A|05B|5M|75M) A_REGEX B1,B2,...   (A_REGEX matched against list names; missing B skipped)"""
import sys, os, re, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
out, SC, AR, BL = sys.argv[1], sys.argv[2], re.compile(sys.argv[3]), sys.argv[4].split(",")
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"
names = V.scope_names()
if SC == "05B": qn = open(SH + "/p1hb/queries.names").read().split()
else: qn = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]
qs = set(qn); truth = {q: set() for q in qn}
TF = [SH + "/runs/up_gpu_all_dense_r3d1_aa1.4.tsv"]
if SC == "05B": TF.append(W + "/phase1/holdB/dense_B.tm04.tsv")
else: TF.append(SH + "/p8s_500000/dense_truth50k.tsv")
if SC in ("5M", "75M"):
    TF += [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, (9 if SC == "5M" else 14) + 1)]
for f in TF:
    assert os.path.exists(f), "missing truth file " + f
    for l in open(f):
        p = l.split("\t", 6)
        if p[0] in qs and p[1] != p[0] and float(p[4]) >= 0.5: truth[p[0]].add(p[1])
def tsv_list(files, strip):
    H = {}
    for f in files:
        if not os.path.exists(f): continue
        for l in open(f):
            p = l.split("\t", 4); q, t = p[0], p[1]
            if strip: q, t = q.replace(".pdb", ""), t.replace(".pdb", "")
            if q in qs: H.setdefault(q, []).append((float(p[2]), t))
    R = {}
    for q in qn:
        seen, L = set(), []
        for _, t in sorted(H.get(q, []), key=lambda x: -x[0]):
            if t != q and t not in seen: seen.add(t); L.append(t)
        R[q] = L
    return R
lists = {}
if SC == "05B": mid = glob.glob(SH + "/p1hb/*_scope.r3d.tsv")
else:
    sz = {"05A": "500000", "5M": "5000000", "75M": "all"}[SC]
    mid = [f for f in glob.glob(SH + f"/*/*@{sz}_K*_scope.r3d.tsv") if "dump50kB" not in f]
for f in sorted(mid):
    lists[os.path.basename(os.path.dirname(f)) + ":" + os.path.basename(f).replace("_scope.r3d.tsv", "")] = tsv_list([f, f.replace("_scope.", "_afdb.")], False)
FS = {"05B": glob.glob(SH + "/p1hb/fs/*.tsv"),
      "05A": glob.glob(SH + "/fs_fixed/fs*_500000.tsv"),
      "5M": glob.glob(SH + "/fs_fixed/fs*_5000000.tsv") + glob.glob(W + "/scratch/fsg_5000000/fsgpu_*_5000000.tsv"),
      "75M": glob.glob(SH + "/fs_scale/fs_*_all.tsv") + glob.glob(SH + "/fs_fixed/fs_exhinf_all.tsv")}[SC]
FS += glob.glob(SH + "/v2/scale/v2*_" + {"05A": "500000", "5M": "5000000", "75M": "all"}.get(SC, "none") + ".tsv")   # zerop v2 rows (v2_20_scale)
for f in sorted(FS):
    b = os.path.basename(f)[:-4]
    if b.startswith(("gpref", "kmer")): continue   # prefilter candidate lists, not search results
    lists[b] = tsv_list([f], True)
qT = [q for q in qn if truth[q]]
res = {"scale": SC, "n_queries": len(qn), "n_with_truth": len(qT), "truth_files": TF, "mean_truth_size": float(np.mean([len(truth[q]) for q in qn])), "methods": {}}
PQ = {}
for m, L in lists.items():
    PQ[m] = {b: np.array([len(set(L[q][:b]) & truth[q]) / b for q in qT]) for b in (100, 300, 1000)}
    res["methods"][m] = {"mean_list_len": float(np.mean([len(L[q]) for q in qn])), **{f"P@{b}": float(PQ[m][b].mean()) for b in (100, 300, 1000)}}
    print("%-95s len %6.0f P100 %.3f P300 %.3f P1000 %.3f" % (m[-95:], res["methods"][m]["mean_list_len"], PQ[m][100].mean(), PQ[m][300].mean(), PQ[m][1000].mean()), flush=True)
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
rng = np.random.default_rng(0); R = 10000; nq = len(qT); idx = rng.integers(0, nq, (R, nq))
fold = [".".join(lab[q].split(".")[:2]) for q in qT]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold])
cw = rng.integers(0, len(fu), (R, len(fu))); wq = np.stack([np.bincount(r, minlength=len(fu)) for r in cw])[:, fi].astype(np.float64)
res["bootstrap"] = {"replicates": R, "clusters": "SCOPe fold of the query", "n_clusters": len(fu)}; res["paired"] = {}
missing = [b for b in BL if b not in PQ]
if missing: print("baselines not present (skipped):", missing, flush=True)
for a_ in [m for m in lists if AR.search(m)]:
    for b_ in [b for b in BL if b in PQ and b != a_]:
        for b in (100, 300, 1000):
            d = PQ[a_][b] - PQ[b_][b]; bs = d[idx].mean(1); bc = (wq * d).sum(1) / wq.sum(1)
            k = f"{a_} - {b_} @{b}"
            res["paired"][k] = {"mean": float(d.mean()), "query_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                "fold_ci": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]}
            print("%-110s %+.3f q[%+.3f, %+.3f] fold[%+.3f, %+.3f]" % (k[-110:], d.mean(), *res["paired"][k]["query_ci"], *res["paired"][k]["fold_ci"]), flush=True)
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
