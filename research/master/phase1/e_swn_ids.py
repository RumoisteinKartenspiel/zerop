"""Rows (afdb.z3i8.keys order) of the AFDB entries in each query's top N by SW/sqrt(min L) of a middle2 swall table
(as p1r3_wide5M_10k.sh). usage: e_swn_ids.py SWALL_TSV OUT_IDS N"""
import sys, os, numpy as np
sw, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); D = "/home/noahh/frontier_testbed/data/afdb50_sample"
H = {}
for l in open(sw):
    p = l.split("\t"); H.setdefault(p[0], []).append((float(p[2]), p[1]))
n2k = {}; Lt = {}
for l in open(D + "/fsdb/afdb50.lookup"): k, n, _ = l.split("\t"); n2k[n] = int(k)
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split(); Lt[int(k)] = int(s_) - 2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
names = V.scope_names(); Lq = {n: len(s) for n, s in zip(names, V.scope_3di(names))}; need = set()
for q, v in H.items():
    sc = sorted(((s / np.sqrt(min(Lq[q], Lt[n2k[t]])), t) for s, t in v), reverse=True)[:N]
    need |= {n2k[t] for _, t in sc}
keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); rows = np.searchsorted(keys, np.array(sorted(need)))
np.savetxt(out + ".tmp", rows, fmt="%d"); os.replace(out + ".tmp", out); print(len(rows))
