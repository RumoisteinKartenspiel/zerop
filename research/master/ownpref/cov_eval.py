"""Coverage of the 0.5 M AFDB structure truth (dense 0p TM >= 0.5, top 50k exhaustive) by candidate sources for the 300 set-A
TEST queries: recall within the top N AFDB candidates, and 'complement' = share of the truth outside the WCCN vector top 10k
that the source's top N holds (what a union partner must add). usage: cov_eval.py N SRC.tsv [SRC.tsv ...]"""
import sys, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
N = int(sys.argv[1]); W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
names = V.scope_names(); qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]; qn = [names[q] for q in qsel]; qs = set(qn)
T = {q: set() for q in qn}
for l in open("/dev/shm/zerop_master/p8s_500000/dense_truth50k.tsv"):
    p = l.split("\t")
    if p[0] in qs and float(p[4]) >= 0.5: T[p[0]].add(p[1])
z = np.load(W + "/phase1/contam/dump50k.sum0.5-wccn0.1+csls@500000.npz"); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
top = z["top"][:, :50000]; want = set(int(keys[r]) for r in np.unique(top[top >= 0])); k2n = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: k2n[int(k)] = n.replace(".pdb", "")
zq = [names[i] for i in z["qsel"]]; assert zq == qn
vec = {q: [k2n[int(keys[r])] for r in z["top"][i] if r >= 0] for i, q in enumerate(qn)}
def load(f):
    H = {}
    for l in open(f):
        p = l.split("\t"); t = p[1].replace(".pdb", "")
        if t.startswith("AF-"): H.setdefault(p[0].replace(".pdb", ""), []).append(t)
    return H
srcs = {"WCCN vector": vec}
for f in sys.argv[2:]: srcs[f.split("/")[-1]] = load(f)
v10 = {q: set(vec[q][:10000]) for q in qn}
qn = [q for q in qn if all(q in H for H in srcs.values())]; print("queries in all sources:", len(qn))
print("%-36s %8s %8s %8s" % ("source", f"R@{N}", "compl.", "|list|"))
for s, H in srcs.items():
    r, c, ln = [], [], []
    for q in qn:
        if not T[q]: continue
        L = set(H.get(q, [])[:N]); ln.append(len(L)); r.append(len(L & T[q]) / len(T[q]))
        out = T[q] - v10[q]
        if out: c.append(len(L & out) / len(out))
    print("%-36s %8.3f %8.3f %8.0f" % (s[:36], np.mean(r), np.mean(c), np.mean(ln)))
