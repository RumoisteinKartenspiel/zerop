"""Bias checks at 0.5 M: (1) for each list, fraction of top-k items that the author truth never assessed (not among the
1000 SCOPe rows / 50,000 dense AFDB rows of that query) and are therefore counted false; (2) truth truncation: TM>=0.5
rows near the 50k cap; (3) queries missing from fs_exh_all and effect of dropping them at 7.5 M."""
import sys, collections, numpy as np, pandas as pd
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"
names = V.scope_names(); qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]; QN = [names[i] for i in qsel]; QS = set(QN)
def load_list(files, strip=False):
    H = collections.defaultdict(list)
    for f in files:
        for l in open(f):
            p = l.split("\t"); q, t = p[0], p[1]
            if strip: q, t = q.replace(".pdb", ""), t.replace(".pdb", "")
            if q != t: H[q].append((float(p[2]), t))
    return {q: [t for _, t in sorted(v, key=lambda x: -x[0])] for q, v in H.items()}
assessed = collections.defaultdict(set); tm = {}; tail = collections.Counter(); pos = collections.Counter()
for f, cap in ((SH + "/runs/up_gpu_all_dense_r3d1_aa1.4.tsv", 1000), (SH + "/p8s_500000/dense_truth50k.tsv", 50000)):
    rk = collections.Counter()
    for ch in pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 4], names=["q", "t", "tm"], dtype={"q": str, "t": str, "tm": np.float32}, chunksize=5_000_000):
        ch = ch[ch.q.isin(QS)]
        for q, t, s in zip(ch.q.values, ch.t.values, ch.tm.values):
            r = rk[q]; rk[q] += 1; assessed[q].add(t)
            if s >= 0.5:
                pos[(f[-12:], q)] += 1
                if r >= cap - cap // 10: tail[(f[-12:], q)] += 1
    nq_tail = sum(1 for (ff, q) in tail if ff == f[-12:])
    print(f"{f}: queries with TM>=0.5 rows in the last 10% of the per-query cap ({cap}): {nq_tail}/300; mean such rows {sum(v for (ff,q),v in tail.items() if ff==f[-12:])/300:.1f}")
L05 = {"ours_gp10k": load_list([SH + f"/p1f2/u20_wccn10k_gp10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")]),
       "ours_km10k": load_list([SH + f"/p1f2/u20_wccn10k_km10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")]),
       "fs_exh_fixed": load_list([SH + "/fs_fixed/fs_exh_500000.tsv"], True)}
for m, L in L05.items():
    for k in (100, 1000):
        un = np.mean([np.mean([t not in assessed[q] for t in L[q][:k]]) for q in QN])
        print(f"0.5M {m}: top{k} fraction never assessed by author truth (counted false): {un:.4f}")
# AFDB targets outside the 0.5M subset?
keys = set(open(SH + "/fs_scale/afdb_500000.keys").read().split())
nm = set()
for l in open("/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t", 2)
    if k in keys: nm.add(n)
print("0.5M subset names", len(nm))
for m, L in L05.items():
    af = [t for q in QN for t in L[q][:1000] if t.startswith("AF-")]
    print(f"0.5M {m}: AFDB targets in top1000 not in the 0.5M subset: {sum(t not in nm for t in af)}/{len(af)}")
Lu = load_list([SH + "/fs_scale/fs_exh_500000.tsv"], True); af = [t for q in QN for t in Lu[q][:1000] if t.startswith("AF-")]
print(f"0.5M fs_scale(unfixed): AFDB targets not in 0.5M subset: {sum(t not in nm for t in af)}/{len(af)}")
Lf = load_list([SH + "/fs_scale/fs_exh_all.tsv"], True)
miss = [q for q in QN if q not in Lf]; print("queries missing from fs_exh_all:", miss, [lab for lab in []])
print("  their list lengths in fs_exh_500000 (fixed):", [len(L05['fs_exh_fixed'].get(q, [])) for q in miss])
print("  their list lengths in ours 7.5M gp10k: see eval; fs_exh_all lens quantiles", np.percentile([len(Lf.get(q, [])) for q in QN], [0, 5, 25, 50, 75, 100]))
