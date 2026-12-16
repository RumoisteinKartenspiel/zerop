"""Follow-up to depth_gap.py: for the truth neighbours that Foldseek exhaustive finds and our best union pipeline
(WCCN 10k + k-mer 10k, middle 20k) misses, which candidate source contains them, and at what depth?
Sources: WCCN vector order (top 50k), Foldseek CPU k-mer prefilter (top 20k), Foldseek-GPU ungapped prefilter (top 20k),
3Di window vectors (multivec_w120, top 5000: multi and global), and the union candidate set itself (20k, i.e. lost in
scoring, not generation). Split by length ratio (Lt/Lq > 2 vs <= 2). usage: depth_gap2.py OUT.json"""
import sys, json, glob, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
out = sys.argv[1]; W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; SH = "/dev/shm/zerop_master"
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
z = np.load(W + "/phase1/contam/dump50k.sum0.5-wccn0.1+csls@500000.npz"); qsel = z["qsel"]; qn = [names[q] for q in qsel]; qs = set(qn)
L = {}; k2n = {}
for l in open(W + "/scratch/fsg_500000/m.lookup"): k, n, _ = l.split("\t"); k2n[k] = n.replace(".pdb", "")
for l in open(W + "/scratch/fsg_500000/m.index"): k, _, ln = l.split("\t"); L[k2n[k]] = int(ln) - 2
truth = {q: set() for q in qn}
for l in open(SH + "/p8s_500000/dense_truth50k.tsv"):
    p = l.split("\t")
    if float(p[4]) >= 0.5 and p[1] != p[0]: truth[p[0]].add(p[1])
need = set()
U = np.load(W + "/phase1/contam/u20_wccn10k_km10k@500000.npz")
mv = np.load(W + "/phase1/multivec_w120_tops.npz")
for a in (z["top"], U["top"], mv["multi_top"], mv["global_top"]): need |= set(int(keys[r]) for r in np.unique(a[a >= 0]))
kn = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in need: kn[int(k)] = n
nm = lambda r: names[-1 - r] if r < 0 else kn[int(keys[r])]
def rk_npz(a, i): return {nm(r): j for j, r in enumerate(a[i]) if r != -(1 << 40)}
def rk_tsv(f):
    H = {}
    for l in open(f):
        p = l.split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
        if q in qs: H.setdefault(q, []).append((float(p[2]), t))
    return {q: {t: j for j, (_, t) in enumerate(sorted(v, reverse=True))} for q, v in H.items()}
mid = {}
for f in glob.glob(SH + "/p1f2/u20_wccn10k_km10k@500000_K20000_swn_*.r3d.tsv"):
    for l in open(f): p = l.split("\t"); mid.setdefault(p[0], []).append((float(p[2]), p[1]))
mid = {q: set(t for _, t in sorted(v, reverse=True)[:1000]) for q, v in mid.items()}
FE = rk_tsv(SH + "/fs_fixed/fs_exh_500000.tsv"); KM = rk_tsv(SH + "/fs_fixed/kmer20k_500000.tsv")
GP = rk_tsv(SH + "/fs_fixed/gpref20k_500000.tsv") if glob.glob(SH + "/fs_fixed/gpref20k_500000.tsv") else {}
mq = {names[q]: i for i, q in enumerate(mv["qsel"])} if "qsel" in mv.files else {q: i for i, q in enumerate(qn)}
stats = {"long (Lt/Lq > 2)": [], "other": []}
for i, q in enumerate(qn):
    fe = {t for t, j in FE.get(q, {}).items() if j < 1000} & truth[q]
    miss = fe - mid.get(q, set())
    if not miss: continue
    V_ = rk_npz(z["top"], i); Ur = rk_npz(U["top"], i); Mm = rk_npz(mv["multi_top"], mq[q]); Mg = rk_npz(mv["global_top"], mq[q])
    for t in miss:
        g = "long (Lt/Lq > 2)" if L.get(t, 0) > 2 * L.get(q, 1) else "other"
        stats[g].append([t in Ur, V_.get(t, 10**6) < 10000, V_.get(t, 10**6) < 50000, KM.get(q, {}).get(t, 10**6) < 10000, KM.get(q, {}).get(t, 10**6) < 20000,
                         GP.get(q, {}).get(t, 10**6) < 20000, Mm.get(t, 10**6) < 5000, Mg.get(t, 10**6) < 5000, (Mm.get(t, 10**6) < 5000) and not (V_.get(t, 10**6) < 50000)])
cols = ["in_union_20k_candidates (lost in scoring)", "wccn_vec_top10k", "wccn_vec_top50k", "kmer_top10k", "kmer_top20k", "gpu_prefilter_top20k",
        "window_vectors_multi_top5000", "global_vectors_top5000", "window_top5000_but_not_vec_top50k"]
res = {"note": __doc__}
for g, a in stats.items():
    a = np.array(a, bool); res[g] = {"n": int(len(a)), **{c: float(a[:, j].mean()) for j, c in enumerate(cols)}} if len(a) else {"n": 0}
    print(g, json.dumps(res[g], indent=0), flush=True)
json.dump(res, open(out, "w"), indent=1)
