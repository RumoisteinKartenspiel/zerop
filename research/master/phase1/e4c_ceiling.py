"""E4c (2026-12-20): where is recall lost at 7.5 M - in the Stage-1 shortlist or in the rescoring?
Same truth as e4_recall.py (per query the 100 closest entries by TM-align qTM, and shorter-chain, among the fully assessed
pool), full 7.5 M only. For each shortlist dump (contam/dump50k*.<method>@all.npz, 300 set-A TEST queries) the share of the
truth inside the shortlist top K = 1k, 3k, 10k, 20k, 50k. This is the ceiling any rescoring of that shortlist can reach.
usage: e4c_ceiling.py OUT.json DUMP.npz [...]"""
doc = __doc__
import sys, os, re, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import e_tm as E, vecs as V
W = E.W; SH = E.SH; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
out, dumps = sys.argv[1], sys.argv[2:]; comp = False
names = V.scope_names(); qn = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]; qs = set(qn)
cand = {q: {} for q in qn}
for f in [SH + "/p8s_500000/dense_truth50k.tsv"] + [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, 15)]:
    for l in open(f):
        p = l.split("\t")
        if p[0] in qs and p[1] != p[0] and p[1].startswith("AF-"):
            v = float(p[4]); d = cand[p[0]]
            if v > d.get(p[1], -1): d[p[1]] = v
pool = {q: set(t for t, _ in sorted(cand[q].items(), key=lambda x: -x[1])[:5000]) for q in qn}
fx = E.read_list([SH + "/fs_fixed/fs_exhinf_all.tsv"], True, qs)
for q in qn: pool[q] |= set(t for t in fx.get(q, [])[:1000] if t.startswith("AF-"))
pairs = {(q, t) for q in qn for t in pool[q]}
tm = E.compute(pairs, th, "e4recall") if comp else E.load_cache()
# subset membership (nested, as v2_afdb_db.py)
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def splitmix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)); z = x
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))
k2n = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t", 2); k2n[int(k)] = n
with np.errstate(over="ignore"):
    order = np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))
rank = {k2n.get(int(keys[i])): r for r, i in enumerate(order)}
SIZES = {"05A": 500000, "5M": 5000000, "75M": len(keys)}
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v2_afdb_db.py")).read()
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fold = [".".join(lab[q].split(".")[:2]) for q in qn]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold])
rng = np.random.default_rng(0); R = 10000; cw = rng.integers(0, len(fu), (R, len(fu)))
wq = np.stack([np.bincount(x, minlength=len(fu)) for x in cw])[:, fi].astype(np.float64)

n2k = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t", 2); n2k[n] = int(k)
row = {int(k): i for i, k in enumerate(keys)}
res = {"definition": doc, "dumps": {}}
N = len(keys); PQ = {}
for kind, f in (("query", lambda a: a[0]), ("shorter", lambda a: max(a))):
    truth = {}
    for q in qn:
        c = sorted(((f(tm[(q, t)]), t) for t in pool[q] if (q, t) in tm), reverse=True)
        truth[q] = np.array([row[n2k[t]] for _, t in c[:100] if t in n2k and n2k[t] in row])
    for fn in dumps:
        d = np.load(fn); top = d["top"]; qd = [names[q] for q in d["qsel"]]; ix = {q: i for i, q in enumerate(qd)}
        r = res["dumps"].setdefault(os.path.basename(fn), {})
        for K in (1000, 3000, 10000, 20000, 50000):
            if K > top.shape[1]: continue
            v = [np.isin(truth[q], top[ix[q], :K]).sum() / max(1, len(truth[q])) for q in qn if q in ix]
            r[f"ceiling@{K}_{kind}"] = float(np.mean(v)); PQ[(os.path.basename(fn), K, kind)] = np.array(v)
        print(kind, "%-90s" % os.path.basename(fn)[-90:], {k: round(x, 3) for k, x in r.items() if k.endswith(kind)}, flush=True)
for pr in [x.split(":") for x in os.environ.get("E4C_PAIRS", "").split(",") if x]:   # A.npz:B.npz -> paired difference A - B with 95 % interval over folds
    for K in (1000, 10000):
        for kind in ("query", "shorter"):
            d = PQ[(pr[0], K, kind)] - PQ[(pr[1], K, kind)]; b = (wq @ d) / wq.sum(1); r = [float(d.mean())] + [float(x) for x in np.percentile(b, [2.5, 97.5])]; res.setdefault("paired", {})[f"{pr[0]} - {pr[1]} @{K}_{kind}"] = r; print(pr[0], "-", pr[1], K, kind, [round(x, 3) for x in r], flush=True)
json.dump(res, open(out, "w"), indent=1)
