"""Phase 1b: Stage-1 recall at scale. Database = SCOPe40 11,202 + N AFDB50-sample distractors (nested hash subsets,
or the AFDB-Clusters representatives); queries = SCOPe TEST folds (fits on DEV folds only).
Recall@K = mean over queries of (exclusive positives in the top-K of the whole database) / (exclusive positives).
usage: scale_recall.py OUT_JSON [--methods m1,m2] [--sizes 0,500000,...|clusters] [--gpu]
Runs on GPU (cupy); the runner sets CUDA_VISIBLE_DEVICES."""
import sys, os, json, time, argparse
import numpy as np
os.environ.setdefault("CUDA_PATH", "/usr")
import cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecs as V

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--methods", default="t0,sum0.5,t0+csls,sum0.5+csls,sum0.5-itq512a,sum0.5-itq512a+csls")
ap.add_argument("--sizes", default="0,500000,2000000,5000000,all,clusters")
ap.add_argument("--budgets", default="300,1000,2000,5000")
ap.add_argument("--csls-a", type=float, default=0.5); ap.add_argument("--csls-k", type=int, default=50)
ap.add_argument("--csls-ref", type=int, default=200000)
a = ap.parse_args()
BUD = [int(x) for x in a.budgets.split(",")]; KMAX = max(BUD)
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
C = "/dev/shm/zerop_master/p1"

# ---- SCOPe part
names = V.scope_names(); dev = V.scope_split(); isdev = np.array([n in dev for n in names])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(lab[n].split(".")[:3]) for n in names])
fold = np.array([".".join(lab[n].split(".")[:2]) for n in names])
qidx = np.where(~isdev)[0]
t0s = V.scope_tier0(names).astype(np.float32)
z3s = np.load(C + "/z3_scope.npy").astype(np.float32)
NS = len(names)
pos_lists = []
for q in qidx:
    p = (fold == fold[q]) & (sf != sf[q]); s = (sf == sf[q]) & (fam != fam[q]); f = (fam == fam[q]); f[q] = False
    pos_lists.append((np.where(f)[0], np.where(s)[0], np.where(p)[0]))

# ---- AFDB part (fp16 Stage-1 vectors in Foldseek key order; 3Di int8 vectors in key order)
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
NA = len(keys)
t0a = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512)
z3a = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
# nested random subsets: rank by splitmix64(key) (independent of the sampling hash, which used the raw key)
def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
with np.errstate(over="ignore"):
    rank = np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))
# AFDB-Clusters representatives present in the sample (v3 cluster reps)
clus_idx = None
if os.path.exists(D + "/vec/clusters_v3.idx.npy"):
    clus_idx = np.load(D + "/vec/clusters_v3.idx.npy")


def z3f(x): return V.l2(np.asarray(x, np.float32))


def build(method, sel):
    """returns (Q (nq,d) float32, DB (N,d) float16 on GPU, bias or None, bytes/entry)"""
    base = method.split("+")[0]
    ta = np.asarray(t0a[sel], np.float32) if len(sel) else np.zeros((0, 512), np.float32)
    ta = V.l2(ta)
    if base == "t0":
        Q = t0s[qidx]; X = np.vstack([t0s, ta]); bpe = 512 * 2
    elif base.startswith("sum"):
        w = float(base[3:].split("-")[0]); za = z3f(z3a[sel]) if len(sel) else np.zeros((0, 256), np.float32)
        S = np.hstack([t0s, np.sqrt(w) * z3s]); A = np.hstack([ta, np.sqrt(w) * za]) if len(sel) else np.zeros((0, 768), np.float32)
        Q = S[qidx]; X = np.vstack([S, A]); bpe = 512 * 2 + 256
        if "-itq" in base:
            nb = int(base.split("-itq")[1].rstrip("a"))
            itq = V.ITQ(nb).fit(S[isdev])
            Q = V.l2(itq.project(Q)); X = np.where(itq.project(X) > 0, 1.0, -1.0) / np.sqrt(nb); bpe = nb // 8
    return Q.astype(np.float32), X.astype(np.float16), bpe


def topk_scores(Qg, Xg, bias, K, bq=512, chunk=500_000):
    """exact top-K ids per query (self excluded) over the full database, merged over chunks"""
    nq = Qg.shape[0]; out = np.zeros((nq, K), np.int64)
    for q0 in range(0, nq, bq):
        q1 = min(nq, q0 + bq); best_v = None; best_i = None
        for c0 in range(0, Xg.shape[0], chunk):
            c1 = min(Xg.shape[0], c0 + chunk)
            S = Qg[q0:q1] @ Xg[c0:c1].T
            S = S.astype(cp.float32)
            if bias is not None: S -= bias[None, c0:c1]
            if c0 < NS:   # self exclusion (queries are SCOPe entries at the front)
                rows = cp.arange(q1 - q0); cols = cp.asarray(qidx[q0:q1]) - c0
                ok = (cols >= 0) & (cols < c1 - c0)
                S[rows[ok], cols[ok]] = -cp.inf
            k = min(K, c1 - c0)
            part = cp.argpartition(-S, k - 1, axis=1)[:, :k]
            pv = cp.take_along_axis(S, part, 1); pi = part + c0
            if best_v is None: best_v, best_i = pv, pi
            else:
                v = cp.concatenate([best_v, pv], 1); i = cp.concatenate([best_i, pi], 1)
                kk = min(K, v.shape[1]); sel = cp.argpartition(-v, kk - 1, axis=1)[:, :kk]
                best_v = cp.take_along_axis(v, sel, 1); best_i = cp.take_along_axis(i, sel, 1)
            del S
        o = cp.argsort(-best_v, axis=1); best_i = cp.take_along_axis(best_i, o, 1)
        kk = best_i.shape[1]; out[q0:q1, :kk] = cp.asnumpy(best_i); out[q0:q1, kk:] = -1
    return out


def recall(top):
    res = {}
    for li, lv in enumerate(("family", "superfamily", "fold")):
        r = {b: [] for b in BUD}
        for qi in range(len(qidx)):
            P = pos_lists[qi][li]
            if len(P) == 0: continue
            rk = np.full(top.shape[1], False); rk = np.isin(top[qi], P)
            cs = np.cumsum(rk)
            for b in BUD: r[b].append(cs[b - 1] / len(P))
        res[lv] = [float(np.mean(r[b])) for b in BUD]
    return res


results = json.load(open(a.out)) if os.path.exists(a.out) else {"budgets": BUD, "n_queries": int(len(qidx)), "runs": {}}
for size in a.sizes.split(","):
    if size == "clusters":
        if clus_idx is None: continue
        sel = np.sort(clus_idx)
    elif size == "all": sel = np.arange(NA)
    else:
        n = int(size)
        if n > NA: continue
        sel = np.sort(rank[:n])
    for m in a.methods.split(","):
        tag = f"{m}@{size}"
        if tag in results["runs"]: continue
        t = time.time()
        Q, X, bpe = build(m, sel)
        Qg = cp.asarray(Q.astype(np.float16)); Xg = cp.asarray(X); del X
        bias = None
        if "+csls" in m:
            # r_t = mean of the k largest similarities of t to a fixed random reference sample of the database
            rs = np.random.default_rng(0).choice(Xg.shape[0], min(a.csls_ref, Xg.shape[0]), replace=False)
            R = Xg[cp.asarray(rs)]; bias = cp.zeros(Xg.shape[0], cp.float32)
            for c0 in range(0, Xg.shape[0], 65536):
                S = (Xg[c0:c0 + 65536] @ R.T).astype(cp.float32)
                bias[c0:c0 + 65536] = cp.sort(cp.partition(S, S.shape[1] - a.csls_k - 1, axis=1)[:, -a.csls_k - 1:], axis=1)[:, :-1].mean(1)  # drop the top one (self, if sampled)
            bias *= a.csls_a
        top = topk_scores(Qg, Xg, bias, KMAX)
        r = recall(top)
        results["runs"][tag] = {"method": m, "size": size, "n_db": int(NS + len(sel)), "bytes_per_entry": bpe,
                                "recall": r, "secs": round(time.time() - t, 1)}
        print(tag, "N", NS + len(sel), {lv: ["%.3f" % x for x in v] for lv, v in r.items()}, "%.0fs" % (time.time() - t), flush=True)
        del Qg, Xg, bias; cp.get_default_memory_pool().free_all_blocks()
        json.dump(results, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
