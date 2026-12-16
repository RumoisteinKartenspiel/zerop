"""P@100/P@1000 on the subsample under (a) author 0p truth and (b) independent Foldseek TM-align truth (exact TM-align,
TM normalised by the shorter chain; also query-normalised). usage: indep_eval.py SIZE DIR"""
import sys, collections, numpy as np, pandas as pd
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
size, D = sys.argv[1], sys.argv[2]
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"
sub = open(D + "/queries.txt").read().split(); SS = set(sub)
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
def load_list(files, strip=False):
    H = collections.defaultdict(list)
    for f in files:
        for l in open(f):
            p = l.split("\t"); q, t = p[0], p[1]
            if strip: q, t = q.replace(".pdb", ""), t.replace(".pdb", "")
            if q in SS and q != t: H[q].append((float(p[2]), t))
    return {q: [t for _, t in sorted(v, key=lambda x: -x[0])] for q, v in H.items()}
if size == "0.5M":
    LL = {"ours_gp10k": load_list([SH + f"/p1f2/u20_wccn10k_gp10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")]),
          "ours_km10k": load_list([SH + f"/p1f2/u20_wccn10k_km10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")]),
          "fs_exh": load_list([SH + "/fs_fixed/fs_exh_500000.tsv"], True)}
    tf = [SH + "/runs/up_gpu_all_dense_r3d1_aa1.4.tsv", SH + "/p8s_500000/dense_truth50k.tsv"]
else:
    LL = {"ours_gp10k": load_list([SH + f"/p1u5/dump50k.u20_wccn10k_gp10k@all_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")]),
          "ours_km10k": load_list([SH + f"/p1u5/dump50k.u20_wccn10k_km10k@all_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")]),
          "fs_exh": load_list([SH + "/fs_scale/fs_exh_all.tsv"], True)}
    tf = [SH + "/runs/up_gpu_all_dense_r3d1_aa1.4.tsv", SH + "/p8s_500000/dense_truth50k.tsv"] + [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, 15)]
# author truth (and 0p TM per pair, for agreement)
TA = collections.defaultdict(set); zp = {}
for f in tf:
    for ch in pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 4], names=["q", "t", "tm"], dtype={"q": str, "t": str, "tm": np.float32}, chunksize=5_000_000):
        ch = ch[ch.q.isin(SS)]
        for q, t, s in zip(ch.q.values, ch.t.values, ch.tm.values):
            zp[(q, t)] = s
            if s >= 0.5 and q != t: TA[q].add(t)
# independent truth
TB, TQ = collections.defaultdict(set), collections.defaultdict(set); tmb = {}
for n in ("scope", "afdb"):
    for l in open(f"{D}/tm_{n}.tsv"):
        q, t, qtm, ttm, alntm, ev, bits, ql, tl = l.rstrip("\n").split("\t")
        qtm, ttm, ql, tl = float(qtm), float(ttm), int(ql), int(tl)
        s = qtm if ql <= tl else ttm; tmb[(q, t)] = s
        if s >= 0.5: TB[q].add(t)
        if qtm >= 0.5: TQ[q].add(t)
want = {(q, t) for L in LL.values() for q in L for t in L[q][:1000]}
print(f"{size}: subsample {len(sub)} queries; pairs in top-1000 lists {len(want)}; TM-align results missing for {len(want - set(tmb))}")
both = [(zp[p], tmb[p]) for p in want if p in zp and p in tmb]
a = np.array(both);
if len(a):
    A, B = a[:, 0] >= 0.5, a[:, 1] >= 0.5
    print(f"pairs with both 0p-TM and TM-align: {len(a)}; agreement {np.mean(A == B):.3f}; 0p+/TMalign- {np.mean(A & ~B):.3f}; 0p-/TMalign+ {np.mean(~A & B):.3f}; pearson {np.corrcoef(a.T)[0,1]:.3f}")
print(f"pairs in lists with no 0p-TM row in author truth files: {len(want - set(zp))}")
def prec(L, T, k, qv): return np.array([len(set(L.get(q, [])[:k]) & T[q]) / k for q in qv])
rng = np.random.default_rng(0)
MINLEN = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # optional: keep only queries whose Foldseek list has >= MINLEN non-self hits
if MINLEN: sub = [q for q in sub if len(LL["fs_exh"].get(q, [])) >= MINLEN]; print("restricted to queries with fs list >=", MINLEN, ":", len(sub))
rows = []
for nm, T in (("author_0pTM", TA), ("TMalign_shorter", TB), ("TMalign_query", TQ)):
    qv = [q for q in sub if T[q]]
    for k in (100, 1000):
        r = {m: prec(LL[m], T, k, qv) for m in LL}
        s = f"[{nm:16s}] n={len(qv)} P@{k}: " + "  ".join(f"{m} {v.mean():.4f}" for m, v in r.items())
        for m in ("ours_gp10k", "ours_km10k"):
            d = r[m] - r["fs_exh"]; bq = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            fold = np.array([".".join(lab[q].split(".")[:2]) for q in qv]); fu, fi = np.unique(fold, return_inverse=True)
            S_ = np.bincount(fi, weights=d, minlength=len(fu)); C_ = np.bincount(fi, minlength=len(fu)).astype(float)
            cw = rng.integers(0, len(fu), (10000, len(fu))); bc = S_[cw].sum(1) / C_[cw].sum(1)
            s += f" | {m}-fs {d.mean():+.4f} q-CI[{np.percentile(bq,2.5):+.4f},{np.percentile(bq,97.5):+.4f}] fold-CI[{np.percentile(bc,2.5):+.4f},{np.percentile(bc,97.5):+.4f}]"
        print(s)
