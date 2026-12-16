"""Two truths at 5 M (coordinator 22:40 item 4) for the 300 phase-1c TEST queries. Structure truth (method-independent):
TM >= 0.5 (0p, shorter chain) among (i) the exhaustive SCOPe run, (ii) the exhaustive 0.5 M run (dense_truth50k), (iii) the
nine chunked exhaustive runs over the other 4.5 M entries (truth5M/chunk*.tm04.tsv; top 50,000 per chunk and query by
final score). No pipeline list contributes. Reports, per pipeline: list length, recall@100/300/1000 and fixed-denominator
precision@k of the structure truth, and SCOPe superfamily recall@1000. Refuses to run unless all nine chunks exist.
usage: truth5M_eval.py OUT.json [5000000|all]   (all: 7.5 M, chunks 1-14)"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; SH = "/dev/shm/zerop_master"
SZ = sys.argv[2] if len(sys.argv) > 2 else "5000000"; NC = 9 if SZ == "5000000" else 14
ch = [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, NC + 1)]; assert all(os.path.exists(f) for f in ch), "missing chunks"
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]; qn = [names[q] for q in qsel]; qs = set(qn)
truth = {q: set() for q in qn}
for f in [SH + "/runs/up_gpu_all_dense_r3d1_aa1.4.tsv", SH + "/p8s_500000/dense_truth50k.tsv"] + ch:
    for l in open(f):
        p = l.split("\t")
        if p[0] in qs and p[1] != p[0] and float(p[4]) >= 0.5: truth[p[0]].add(p[1])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
uni = set(open(W + "/phase0/split/scope11202_all.txt").read().split())
sfpos = {q: {t for t in uni if t != q and lab[t].split(".")[:3] == lab[q].split(".")[:3] and lab[t] != lab[q]} for q in qn}
lists = {}
def tsv_list(files, col=2, strip=False):
    H = {}
    for f in files:
        for l in open(f):
            p = l.split("\t"); q, t = (p[0].replace(".pdb", ""), p[1].replace(".pdb", "")) if strip else (p[0], p[1])
            H.setdefault(q, []).append((float(p[col]), t))
    return {q: [t for _, t in sorted(H.get(q, []), reverse=True) if t != q] for q in qn}
for f in sorted(glob.glob(SH + f"/*/*@{SZ}_K*_scope.r3d.tsv")):
    lists["middle2 " + os.path.basename(f).replace("_scope.r3d.tsv", "")] = tsv_list([f, f.replace("_scope.", "_afdb.")])
for f in sorted((glob.glob(SH + "/fs_fixed/fs*_5000000.tsv") + glob.glob(W + "/scratch/fsg_5000000/fsgpu_*_5000000.tsv") if SZ == "5000000" else glob.glob(SH + "/fs_scale/fs_*_all.tsv"))):
    lists[os.path.basename(f)[:-4]] = tsv_list([f], strip=True)
need = set()
for f in sorted(glob.glob(W + f"/phase1/contam/dump50k.*@{SZ}.npz")):
    if "union" in f: continue
    z = np.load(f); need |= set(int(keys[r]) for r in np.unique(z["top"][:, :1000][z["top"][:, :1000] >= 0]))
k2n = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in need: k2n[int(k)] = n
for f in sorted(glob.glob(W + f"/phase1/contam/dump50k.*@{SZ}.npz")):
    if "union" in f: continue
    z = np.load(f); lists[os.path.basename(f)[8:-len(f"@{SZ}.npz")] + " Stage 1 (vector order)"] = {qn[i]: [names[-1 - r] if r < 0 else k2n[int(keys[r])] for r in z["top"][i, :1000]] for i in range(len(qn))}
res = {"n_queries": len(qn), "mean_truth_size": float(np.mean([len(truth[q]) for q in qn])),
       "mean_truth_afdb": float(np.mean([sum(t.startswith("AF-") for t in truth[q]) for q in qn])),
       "truth_note": "TM >= 0.5 from exhaustive 0p runs only (SCOPe; 0.5 M top 50k; 9 x 0.5 M chunks top 50k each); no pipeline list contributes",
       "methods": {}}
for m, L in lists.items():
    r = {"mean_list_len": float(np.mean([len(L[q]) for q in qn]))}
    for nm, T in (("scope_sf_labels", sfpos), ("structure_tm0.5", truth)):
        for b in (100, 300, 1000):
            r[f"{nm}@{b}"] = float(np.mean([len(set(L[q][:b]) & T[q]) / len(T[q]) for q in qn if T[q]]))
            r[f"{nm}_precision@{b}"] = float(np.mean([len(set(L[q][:b]) & T[q]) / b for q in qn if T[q]]))
    res["methods"][m] = r; print(m, {k: round(v, 3) for k, v in r.items()}, flush=True)
json.dump(res, open(out, "w"), indent=1)
