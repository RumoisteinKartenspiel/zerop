"""H5 test T5 (owner 2026-12-17, 1 B hypotheses): database-side kNN graph + 2-hop expansion (transitive homology,
as in MMseqs2 cascaded clustering / PSI-search intermediate sequences) at 0.5 M AFDB entries.
One-off: k-NN graph (k = 50) of the 0.5 M AFDB subset (splitmix seed 20261215, as p8s_500000) in the M2 space
x = [t0, sqrt(0.5) z3]; CSLS r_t = mean of the 50 neighbour similarities comes for free. Per query (300 phase-1c TEST
queries, truth = 0p TM >= 0.5 from the dense 0.5 M run): candidate budget B in {1000, 3000, 10000}.
  flat : top-B by S(q,t) = cos(q,t) - 0.5 r_t
  graph: top-B/2 flat  U  top-B/2 by g(t) = max over the 64 best seeds s of S(q,s) + cos(s,t), t in N50(s)
Recall at budget = |candidates & truth| / |truth| (AFDB part only). Also: graph build time, bytes (k x 4 B ids per entry).
usage: h1b_graph.py OUT.json"""
import sys, os, json, time, numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
out = sys.argv[1]; K = 50; t0_ = time.time()
sel = np.loadtxt(SH + "/p8s_500000/ids.txt", dtype=np.int64) if os.path.exists(SH + "/p8s_500000/ids.txt") else None
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
if sel is None:
    def splitmix(x):
        x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return x ^ (x >> np.uint64(31))
    with np.errstate(over="ignore"): sel = np.sort(np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))[:500000])
T0 = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(len(keys), 512)
Z3 = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
t0 = V.l2(np.asarray(T0[sel], np.float32)); z3 = V.l2(np.asarray(Z3[sel], np.float32))
X = np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float16); N = len(X)
# names of the selected entries (truth uses AF-... names)
look = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t", 2); look[int(k)] = n
anames = [look[int(keys[i])] for i in sel]; aix = {n: i for i, n in enumerate(anames)}
# graph build on GPU
Xg = cp.asarray(X); NB = cp.empty((N, K), cp.int32); SB = cp.empty((N, K), cp.float16); cp.cuda.Device().synchronize(); tb = time.time()
for c in range(0, N, 256):
    S = Xg[c:c + 256] @ Xg.T; r = cp.arange(S.shape[0]); S[r, c + r] = -60000
    nb = cp.argpartition(-S, K, axis=1)[:, :K]; NB[c:c + 256] = nb.astype(cp.int32); SB[c:c + 256] = cp.take_along_axis(S, nb, 1)
cp.cuda.Device().synchronize(); build_s = time.time() - tb
rt = SB.astype(cp.float32).mean(1)
# queries + truth
names = V.scope_names(); qn = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]
zm = V.Z3Model.load(W + "/phase1/z3model_dev.npz")
Q = np.hstack([V.scope_tier0(qn), np.sqrt(0.5) * zm.transform(V.scope_3di(qn))]).astype(np.float16)
truth = {q: set() for q in qn}
for l in open(SH + "/p8s_500000/dense_truth50k.tsv"):
    p = l.split("\t", 6)
    if p[0] in truth and float(p[4]) >= 0.5 and p[1] in aix: truth[p[0]].add(aix[p[1]])
res = {"protocol": __doc__, "N": N, "k": K, "graph_build_s": build_s, "graph_bytes_per_entry": 4 * K, "budgets": {}}
Qg = cp.asarray(Q)
for B in (1000, 3000, 10000):
    rf, rg, nq = [], [], 0
    for i, q in enumerate(qn):
        T = truth[q]
        if not T: continue
        s = (Xg @ Qg[i]).astype(cp.float32) - 0.5 * rt
        flat = cp.argpartition(-s, B)[:B]
        half = cp.argpartition(-s, B // 2)[:B // 2]
        seeds = cp.argpartition(-s, 64)[:64]
        nbr = NB[seeds].ravel(); g = (s[seeds][:, None] + SB[seeds].astype(cp.float32)).ravel()
        order = cp.argsort(-g); nbr = nbr[order]
        hs = set(cp.asnumpy(half).tolist()); add = []
        for t in cp.asnumpy(nbr).tolist():
            if t not in hs: hs.add(t); add.append(t)
            if len(add) >= B - B // 2: break
        if len(add) < B - B // 2:   # graph ran dry: fill with the next flat candidates
            for t in cp.asnumpy(flat[cp.argsort(-s[flat])]).tolist():
                if t not in hs: hs.add(t); add.append(t)
                if len(add) >= B - B // 2: break
        fset = set(cp.asnumpy(flat).tolist())
        rf.append(len(fset & T) / len(T)); rg.append(len(hs & T) / len(T)); nq += 1
    rf, rg = np.array(rf), np.array(rg); d = rg - rf
    bs = np.random.default_rng(0).choice(len(d), (10000, len(d))); bm = d[bs].mean(1)
    res["budgets"][B] = {"queries": nq, "recall_flat": float(rf.mean()), "recall_graph": float(rg.mean()),
                         "diff": float(d.mean()), "diff_ci95_per_query": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
    print(B, res["budgets"][B], flush=True)
res["total_s"] = time.time() - t0_
json.dump(res, open(out, "w"), indent=1)
