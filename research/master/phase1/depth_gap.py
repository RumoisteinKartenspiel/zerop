"""What do the structure-truth neighbours look like that Foldseek exhaustive finds and our best pipelines miss? (coordinator
00:31). 0.5 M, 300 TEST queries, dense-only 50k truth (TM >= 0.5, shorter chain). For each pipeline P (our lists) the
targets in Foldseek-exhaustive top 1000 that are truth but not in P's top 1000 ("missed") are compared with the truth
targets both found ("shared"): length ratio Lt/Lq, TM normalised by the longer chain (col 3) vs by the shorter (col 4),
and the target's rank in our WCCN vector order (top 50k; > 50k = never a candidate). usage: depth_gap.py OUT.json"""
import sys, json, glob, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; SH = "/dev/shm/zerop_master"
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
z = np.load(W + "/phase1/contam/dump50k.sum0.5-wccn0.1+csls@500000.npz"); qn = [names[q] for q in z["qsel"]]; qs = set(qn)
# lengths from the Foldseek DB of the 0.5 M subset + SCOPe queries (index length - 2 = residues)
L = {}; k2n = {}
for l in open(W + "/scratch/fsg_500000/m.lookup"): k, n, _ = l.split("\t"); k2n[k] = n.replace(".pdb", "")
for l in open(W + "/scratch/fsg_500000/m.index"): k, _, ln = l.split("\t"); L[k2n[k]] = int(ln) - 2
tm = {}
for l in open(SH + "/p8s_500000/dense_truth50k.tsv"):
    p = l.split("\t")
    if float(p[4]) >= 0.5 and p[1] != p[0]: tm[(p[0], p[1])] = (float(p[3]), float(p[4]))
truth = {q: set() for q in qn}
for (q, t) in tm: truth.setdefault(q, set()).add(t)
def tsv(f, strip=False):
    H = {}
    for l in open(f):
        p = l.split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
        H.setdefault(q, []).append((float(p[2]), t))
    return {q: [t for _, t in sorted(v, reverse=True) if t != q][:1000] for q, v in H.items()}
def mid(tag):
    H = {}
    for f in glob.glob(f"{SH}/p1f2/{tag}_a*.r3d.tsv") + glob.glob(f"{SH}/p1f2/{tag}_s*.r3d.tsv"):
        for l in open(f): p = l.split("\t"); H.setdefault(p[0], []).append((float(p[2]), p[1]))
    return {q: [t for _, t in sorted(v, reverse=True) if t != q][:1000] for q, v in H.items()}
need = set(int(keys[r]) for r in np.unique(z["top"][z["top"] >= 0])); kn = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in need: kn[int(k)] = n
vrank = {qn[i]: {(names[-1 - r] if r < 0 else kn[int(keys[r])]): j for j, r in enumerate(z["top"][i])} for i in range(len(qn))}
FE = tsv(SH + "/fs_fixed/fs_exh_500000.tsv")
pipes = {"WCCN middle 10k (swn)": mid("dump50k.sum0.5-wccn0.1+csls@500000_K10000_swn"),
         "vector 5k + Foldseek ms10k 5k, middle (swn)": mid("union_v5k_fs5k@500000_K10000_swn"),
         "WCCN 10k + k-mer 10k, middle 20k (swn)": mid("u20_wccn10k_km10k@500000_K20000_swn")}
def summ(pairs):
    if not pairs: return {}
    lr = np.array([L.get(t, np.nan) / L[q] for q, t in pairs]); a = np.array([tm[(q, t)] for q, t in pairs])
    vr = np.array([vrank[q].get(t, 10 ** 6) for q, t in pairs])
    return {"n": len(pairs), "len_ratio_median": float(np.nanmedian(lr)), "len_ratio_lt_0.5": float(np.nanmean(lr < 0.5)), "len_ratio_gt_2": float(np.nanmean(lr > 2)),
            "tm_longer_median": float(np.median(a[:, 0])), "tm_shorter_median": float(np.median(a[:, 1])), "tm_longer_lt_0.5": float(np.mean(a[:, 0] < 0.5)),
            "vector_rank_le_10k": float(np.mean(vr < 10000)), "vector_rank_10k_50k": float(np.mean((vr >= 10000) & (vr < 50000))), "vector_rank_gt_50k": float(np.mean(vr >= 50000))}
res = {"note": __doc__, "pipelines": {}}
for nm, P in pipes.items():
    if not P: continue
    miss, shared, ours_only = [], [], []
    for q in qn:
        T = truth.get(q, set()); E = set(FE.get(q, [])) & T; O = set(P.get(q, [])) & T
        miss += [(q, t) for t in E - O]; shared += [(q, t) for t in E & O]; ours_only += [(q, t) for t in O - E]
    res["pipelines"][nm] = {"missed_by_ours_found_by_fs_exh": summ(miss), "found_by_both": summ(shared), "found_by_ours_only": summ(ours_only)}
    print(nm, json.dumps(res["pipelines"][nm], indent=0)[:1500], flush=True)
json.dump(res, open(out, "w"), indent=1)
