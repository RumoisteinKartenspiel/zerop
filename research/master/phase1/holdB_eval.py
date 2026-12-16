"""Hold-out B evaluation (see holdB_prep.py): structure truth = TM >= 0.5 (shorter chain) from exhaustive 0p runs only
(SCOPe all-vs-all run + dense 0.5 M AFDB run of the B queries, top 50,000 by score 3D-rescored), fixed-denominator
precision P@100/300/1000, and SCOPe exclusive superfamily recall@1000. Lists: middle2 outputs in MIDDLE_DIR (p1hb) and the
Foldseek / Foldseek-GPU lists of B. usage: holdB_eval.py DENSE_TSV MIDDLE_DIR FS_DIR OUT.json"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
DT, MD, FD, out = sys.argv[1:5]; W = "/home/noahh/frontier_testbed/zerop_master"
qn = open(f"{MD}/queries.names").read().split(); qs = set(qn); truth = {q: set() for q in qn}
for l in open("/dev/shm/zerop_master/runs/up_gpu_all_dense_r3d1_aa1.4.tsv"):
    p = l.split("\t")
    if p[0] in qs and p[1] != p[0] and float(p[4]) >= 0.5: truth[p[0]].add(p[1])
for l in open(DT):
    p = l.split("\t")
    if p[0] in qs and float(p[4]) >= 0.5: truth[p[0]].add(p[1])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
uni = set(open(W + "/phase0/split/scope11202_all.txt").read().split())
sfpos = {q: {t for t in uni if t != q and lab[t].split(".")[:3] == lab[q].split(".")[:3] and lab[t] != lab[q]} for q in qn}
lists = {}
for f in sorted(glob.glob(f"{MD}/*_scope.r3d.tsv")):
    tag = os.path.basename(f).replace("_scope.r3d.tsv", ""); H = {}
    for g_ in (f, f.replace("_scope.", "_afdb.")):
        if not os.path.exists(g_): continue
        for l in open(g_):
            p = l.split("\t"); H.setdefault(p[0], []).append((float(p[2]), p[1]))
    lists[f"middle2 {tag}"] = {q: [t for _, t in sorted(H.get(q, []), reverse=True) if t != q] for q in qn}
for f in sorted(glob.glob(f"{FD}/*.tsv")):
    H = {}
    for l in open(f):
        p = l.split("\t"); H.setdefault(p[0].replace(".pdb", ""), []).append((float(p[2]), p[1].replace(".pdb", "")))
    lists[os.path.basename(f)[:-4]] = {q: [t for _, t in sorted(H.get(q, []), reverse=True) if t != q] for q in qn}
res = {"n_queries": len(qn), "mean_truth_size": float(np.mean([len(truth[q]) for q in qn])), "dense_truth_file": DT, "methods": {}}
for m, L in lists.items():
    r = {"mean_list_len": float(np.mean([len(L[q]) for q in qn]))}
    for nm, T in (("scope_sf_labels", sfpos), ("structure_tm0.5", truth)):
        for b in (100, 300, 1000):
            r[f"{nm}@{b}"] = float(np.mean([len(set(L[q][:b]) & T[q]) / len(T[q]) for q in qn if T[q]]))
            r[f"{nm}_precision@{b}"] = float(np.mean([len(set(L[q][:b]) & T[q]) / b for q in qn if T[q]]))
    res["methods"][m] = r; print("%-70s P100 %.3f P300 %.3f P1000 %.3f sf %.3f" % (m[-70:], r["structure_tm0.5_precision@100"], r["structure_tm0.5_precision@300"], r["structure_tm0.5_precision@1000"], r["scope_sf_labels@1000"]), flush=True)
# paired bootstrap for the key comparisons (difference of structure precision@b): protocol C4, 10,000 replicates, resampling
# query clusters (SCOPe fold of the query; queries of one fold move together) -> "paired_cluster_bootstrap"; the plain
# per-query bootstrap (10,000) is kept as "paired_bootstrap".
qT = [q for q in qn if truth[q]]
PQ = {m: {b: np.array([len(set(L[q][:b]) & truth[q]) / b for q in qT]) for b in (100, 300, 1000)} for m, L in lists.items()}
rng = np.random.default_rng(0); nq = len(qT); R = 10000; idx = rng.integers(0, nq, (R, nq))
fold = [".".join(lab[q].split(".")[:2]) for q in qT]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold]); nf = len(fu)
cw = rng.integers(0, nf, (R, nf)); cnt = np.stack([np.bincount(r, minlength=nf) for r in cw])   # times each fold is drawn
wq = cnt[:, fi].astype(np.float64)                                                                # query weights per replicate
res["paired_bootstrap"] = {}; res["paired_cluster_bootstrap"] = {}; res["bootstrap"] = {"replicates": R, "clusters": "SCOPe fold of the query", "n_clusters": nf}
cmp_a = [m for m in lists if ("u20" in m and "r3d" in m) or "wccn0.1+csls@500000_K10000_swn_r3d5000" in m or "wtm" in m and "r3d" in m or m.startswith("middle2 eng_")]
for a_ in cmp_a:
    for b_ in ("fs_exhinf_B", "fs_exh_B", "fs_ms10k_B", "fs_ms100k_B"):   # fs_exhinf_B: protocol setting -e inf (fs_exh_B ran -e 10)
        if b_ not in PQ: continue
        for b in (100, 300, 1000):
            d = PQ[a_][b] - PQ[b_][b]; bs = d[idx].mean(1); bc = (wq * d).sum(1) / wq.sum(1)
            k = f"{a_} - {b_} @{b}"
            res["paired_bootstrap"][k] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["paired_cluster_bootstrap"][k] = [float(d.mean()), float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]
            print("%-90s %+.3f [%+.3f, %+.3f] cluster [%+.3f, %+.3f]" % (f"{a_[-45:]} - {b_} @{b}", d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.percentile(bc, 2.5), np.percentile(bc, 97.5)), flush=True)
json.dump(res, open(out, "w"), indent=1)
