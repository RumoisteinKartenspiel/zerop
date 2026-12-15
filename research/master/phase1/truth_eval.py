"""Phase 1 direction (4): two truths side by side at 0.5 M for the 300 phase-1c TEST queries.
(a) SCOPe labels: exclusive superfamily positives (as everywhere). (b) Structure truth: every target (SCOPe or AFDB)
whose exhaustive 0p alignment has TM >= 0.5 (shorter chain): AFDB from the exhaustive run of p1g (top 3000 per query
by score rescored; beyond that assumed below 0.5), SCOPe from the exhaustive SCOPe run (top 1000 per query).
For each method's ranked list: recall of (a) and (b) in the top 100 / 1000.
usage: truth_eval.py OUT.json"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]; qn = [names[q] for q in qsel]; qs = set(qn)
truth = {q: set() for q in qn}; score_s, score_a = {}, {}
for l in open("/dev/shm/zerop_master/runs/up_gpu_all_dense_r3d1_aa1.4.tsv"):
    p = l.split("\t")
    if p[0] in qs and p[1] != p[0]:
        score_s[(p[0], p[1])] = float(p[2])
        if float(p[4]) >= 0.5: truth[p[0]].add(p[1])
dense_n = {}; dense_pos_tail = {}
DT = "/dev/shm/zerop_master/p8s_500000/dense_truth50k.tsv"; DMAX = 50000
if not os.path.exists(DT): DT = "/dev/shm/zerop_master/p8s_500000/dense_truth10k.tsv"; DMAX = 10000
if not os.path.exists(DT): DT = "/dev/shm/zerop_master/p8s_500000/dense_truth.tsv"; DMAX = 3000
for l in open(DT):
    p = l.split("\t"); k = dense_n.get(p[0], 0); dense_n[p[0]] = k + 1
    if float(p[4]) >= 0.5:
        truth[p[0]].add(p[1])
        if k >= DMAX - 500: dense_pos_tail[p[0]] = dense_pos_tail.get(p[0], 0) + 1   # TM >= 0.5 among SW ranks 2501-3000: truth likely truncated
for l in glob.glob("/dev/shm/zerop_master/p1c/dump.*@500000_hits.tsv"):
    for x in open(l):
        p = x.split("\t"); score_a[(p[0], p[1])] = float(p[2])
        if p[0] in qs and float(p[4]) >= 0.5: truth[p[0]].add(p[1])   # union truth: every aligned pair with TM >= 0.5
dense_only = {q: set(v) for q, v in truth.items()}
for l in glob.glob("/dev/shm/zerop_master/p1f*/*.r3d.tsv"):
    for x in open(l):
        p = x.split("\t")
        if p[0] in qs and p[1] != p[0] and float(p[4]) >= 0.5: truth[p[0]].add(p[1])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
uni = set(open(W + "/phase0/split/scope11202_all.txt").read().split())
sfpos = {q: {t for t in uni if t != q and lab[t].split(".")[:3] == lab[q].split(".")[:3] and lab[t] != lab[q]} for q in qn}
k2n = {}
need = set()
for f in glob.glob(W + "/phase1/contam/dump.*@500000.npz") + [f for f in glob.glob(W + "/phase1/multivec_*_tops.npz") if "_5M" not in f]:
    z = np.load(f)
    for k in z.files:
        if k != "qsel": need |= set(int(keys[r]) for r in np.unique(z[k][z[k] >= 0]))
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in need: k2n[int(k)] = n
tn = lambda r: names[-1 - r] if r < 0 else k2n[int(keys[r])]
lists = {}
for f in sorted(glob.glob(W + "/phase1/ungapped_*_K*_top1000.npz")):
    if "@" in f or "_5M_" in f or "_all_" in f: continue
    z = np.load(f); need_ = set(int(keys[r]) for r in np.unique(z["top"][z["top"] >= 0])) - set(k2n)
    if need_:
        for l in open(D + "/fsdb/afdb50.lookup"):
            k, n, _ = l.split("\t")
            if int(k) in need_: k2n[int(k)] = n
    lists[f"ungapped middle {os.path.basename(f)[9:-12]} (before rescoring)"] = {qn[i]: [tn(r) for r in z["top"][i, :1000]] for i in range(len(qn))}
for f in sorted(glob.glob("/dev/shm/zerop_master/p1f2/*_K*_scope.r3d.tsv")):
    if "dump50kdev" in f: continue
    tag = os.path.basename(f).replace("_scope.r3d.tsv", ""); H = {}
    for g_ in (f, f.replace("_scope.", "_afdb.")):
        for l in open(g_):
            p = l.split("\t"); H.setdefault(p[0], []).append((float(p[2]), p[1]))
    lists[f"middle2 {tag}"] = {q: [t for _, t in sorted(H.get(q, []), reverse=True) if t != q] for q in qn}
for f in sorted(glob.glob(W + "/phase1/contam/dump.*@500000.npz")):
    tag = os.path.basename(f)[5:-len("@500000.npz")]
    if tag in ("t0", "sum0.5+csls"): continue
    z = np.load(f); lists[f"{tag} Stage 1"] = {qn[i]: [tn(r) for r in z["top"][i, :1000]] for i in range(len(qn))}
for tag in ("t0", "sum0.5+csls"):
    z = np.load(W + f"/phase1/contam/dump.{tag}@500000.npz")
    lists[f"{tag} Stage 1"] = {qn[i]: [tn(r) for r in z["top"][i, :1000]] for i in range(len(qn))}
    fin = {}
    for i in range(len(qn)):
        c = [tn(r) for r in z["top"][i, :1000]]
        sc = [score_s.get((qn[i], t), -1e9) if not t.startswith("AF-") else score_a.get((qn[i], t), -1e9) for t in c]
        fin[qn[i]] = [c[j] for j in np.argsort(-np.array(sc), kind="stable")]
    lists[f"{tag} K1000 + alignment"] = fin
for f in sorted(glob.glob(W + "/phase1/multivec_*_tops.npz")):
    if "_5M" in f: continue   # truth exists for the 0.5 M subset only
    z = np.load(f)
    for k in ("global_top", "multi_top"): lists[f"{os.path.basename(f)[:-9]} {k}"] = {qn[i]: [tn(r) for r in z[k][i, :1000]] for i in range(len(qn))}
FSD = "/dev/shm/zerop_master/fs_fixed" if glob.glob("/dev/shm/zerop_master/fs_fixed/fs_*_500000.tsv") else "/dev/shm/zerop_master/fs_scale"   # fs_fixed: AFDB names corrected (phase8/fs_fix_names.py)
for f in sorted(glob.glob(FSD + "/fs_*_500000.tsv") + glob.glob("/dev/shm/zerop_master/fs_fixed/fsgpu_*_500000.tsv")):
    H = {}
    for l in open(f):
        p = l.split("\t"); H.setdefault(p[0].replace(".pdb", ""), []).append((float(p[2]), p[1].replace(".pdb", "")))
    lists[os.path.basename(f)[:-4]] = {q: [t for _, t in sorted(H.get(q, []), reverse=True) if t != q] for q in qn}
for f in sorted(glob.glob("/dev/shm/zerop_master/p1f/*_K*_scope.r3d.tsv")):
    tag = os.path.basename(f).replace("_scope.r3d.tsv", ""); H = {}
    for g_ in (f, f.replace("_scope.", "_afdb.")):
        for l in open(g_):
            p = l.split("\t"); H.setdefault(p[0], []).append((float(p[2]), p[1]))
    lists[f"middle SW {tag}"] = {q: [t for _, t in sorted(H.get(q, []), reverse=True) if t != q] for q in qn}
res = {"n_queries": len(qn), "mean_truth_size": float(np.mean([len(truth[q]) for q in qn])), "truth_note": "union of TM >= 0.5 pairs from: exhaustive SCOPe 0p run, exhaustive 0.5 M run (SW top 3000 rescored), and every pair aligned + rescored by any evaluated pipeline", "mean_truth_added_by_pipelines": float(np.mean([len(truth[q]) for q in qn]) - np.mean([len(dense_only[q]) for q in qn])), "mean_truth_afdb": float(np.mean([sum(t.startswith("AF-") for t in truth[q]) for q in qn])),
       "dense_truth_file": DT, "foldseek_lists": FSD, "queries_with_truth_in_last_500_sw_ranks": int(sum(1 for q in qn if dense_pos_tail.get(q, 0) > 0)), "mean_tm05_in_last_500_sw_ranks": float(np.mean([dense_pos_tail.get(q, 0) for q in qn])), "methods": {}}
for m, L in lists.items():
    r = {"mean_list_len": float(np.mean([len(L[q]) for q in qn]))}
    # three truths: SCOPe labels; structure union (dense SW-ranked exhaustive run + every aligned list); structure dense-only
    # (the exhaustive 0p run alone: independent of which methods returned which lists)
    for nm, T in (("scope_sf_labels", sfpos), ("structure_tm0.5", truth), ("structure_dense_only", dense_only)):
        for b in (100, 300, 1000):
            v = [len(set(L[q][:b]) & T[q]) / len(T[q]) for q in qn if T[q]]; r[f"{nm}@{b}"] = float(np.mean(v))
            v = [len(set(L[q][:b]) & T[q]) / b for q in qn if T[q]]; r[f"{nm}_precision@{b}"] = float(np.mean(v))   # fixed denominator b: short lists are not rewarded
    res["methods"][m] = r; print(m, {k: round(v, 3) for k, v in r.items()}, flush=True)
json.dump(res, open(out, "w"), indent=1)
