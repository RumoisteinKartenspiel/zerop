"""Phase 1b: Stage-1 recall at scale. Database = SCOPe40 11,202 + N AFDB50-sample distractors (nested hash subsets,
or the AFDB-Clusters representatives); queries = SCOPe TEST folds (fits on DEV folds only).
Recall@K = mean over queries of (exclusive positives in the top-K of the whole database) / (exclusive positives).
usage: scale_recall.py OUT_JSON [--methods m1,m2] [--sizes 0,500000,...|clusters] [--gpu]
Runs on GPU (cupy); the runner sets CUDA_VISIBLE_DEVICES."""
import sys, os, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "16")
import numpy as np
os.environ.setdefault("CUDA_PATH", "/usr")
import cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecs as V

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--methods", default="t0,sum0.5,t0+csls,sum0.5+csls,sum0.5-itq512a,sum0.5-itq512a+csls,sum0.5-pq128+csls,sum0.5-pca128i8+csls")
ap.add_argument("--sizes", default="0,500000,2000000,5000000,all,clusters")
ap.add_argument("--budgets", default="300,1000,2000,5000")
ap.add_argument("--csls-a", type=float, default=0.5); ap.add_argument("--csls-k", type=int, default=50)
ap.add_argument("--csls-ref", type=int, default=200000)
ap.add_argument("--split", default="test", choices=["test", "dev"]); ap.add_argument("--dump-top", default=""); ap.add_argument("--dump-n", type=int, default=300)
ap.add_argument("--dump-seed", type=int, default=3); ap.add_argument("--dump-exclude", default="")   # second, disjoint query subset (hold-out B)
a = ap.parse_args()
BUD = [int(x) for x in a.budgets.split(",")]; KMAX = max(BUD)
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
C = "/dev/shm/zerop_master/p1"

# ---- SCOPe part
names = V.scope_names(); dev = V.scope_split(); isdev = np.array([n in dev for n in names])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(lab[n].split(".")[:3]) for n in names])
fold = np.array([".".join(lab[n].split(".")[:2]) for n in names])
qidx = np.where(isdev if a.split == "dev" else ~isdev)[0]   # dev: only for choosing middle-stage variants (phase 1 direction 1)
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
        if "-mlp" in base:
            # learned non-linear map trained on AFDB-only TM labels (train_mlp.py); applied to every entry
            mname = base.split("-mlp")[1].split("-")[0] or "afdb"; beta = None
            if mname.startswith("c") and "_" in mname:   # -mlpc<beta>_<name>: concatenate [x, sqrt(beta) u] (score = cos + beta cos_learned)
                beta, mname = float(mname[1:].split("_")[0]), mname.split("_", 1)[1]
            mp = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"mlp_{mname}.npz"))
            def _f(Z):
                Z = Z - mp["mu"]; h = Z @ mp["A"].T + np.maximum(Z @ mp["W1"].T + mp["b1"], 0) @ mp["W2"].T; return V.l2(h.astype(np.float32))
            Xn = np.empty((len(X), mp["A"].shape[0]), np.float32)
            for i in range(0, len(X), 200000): Xn[i:i + 200000] = _f(X[i:i + 200000])
            if beta is None: X = Xn; Q = _f(Q); S = _f(S); bpe = 2 * Xn.shape[1]
            else:
                rb = np.float32(np.sqrt(beta)); X = np.hstack([X, rb * Xn]); Q = np.hstack([Q, rb * _f(Q)]); S = np.hstack([S, rb * _f(S)]); bpe += 2 * Xn.shape[1]
        if "-wccn" in base:
            # supervised linear metric fitted on DEV domains: (Sw + lam*max_eig I)^(-1/2) (x - mu), Sw = within-superfamily
            # covariance (lam chosen by 2-fold CV over DEV folds, wccn_cv.py: 0.1)
            lam = float(base.split("-wccn")[1].split("-")[0]); D_ = S[isdev].astype(np.float64); g_ = sf[isdev]; mu = D_.mean(0)
            Cw = np.zeros((D_.shape[1], D_.shape[1]))
            for s_ in np.unique(g_):
                mm = g_ == s_
                if mm.sum() > 1: Y_ = D_[mm] - D_[mm].mean(0); Cw += Y_.T @ Y_
            Cw /= len(D_); ev, U = np.linalg.eigh(Cw); Mw = (U @ np.diag(1 / np.sqrt(ev + lam * ev.max())) @ U.T).astype(np.float32)
            for i in range(0, len(X), 500000): X[i:i + 500000] = V.l2((X[i:i + 500000] - mu.astype(np.float32)) @ Mw)
            Q = V.l2((Q - mu.astype(np.float32)) @ Mw); S = V.l2((S - mu.astype(np.float32)) @ Mw)
        if "-wtm" in base:
            # WCCN fitted on AFDB structure pairs only (TM >= 0.5; fit_wtm.py), no SCOPe labels: wccn_tm_l<lam>.npz
            lam = base.split("-wtm")[1].split("-")[0]
            mw = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"wccn_tm_l{lam}.npz")); mu_, Mw = mw["mu"], mw["M"]
            for i in range(0, len(X), 500000): X[i:i + 500000] = V.l2((X[i:i + 500000] - mu_) @ Mw)
            Q = V.l2((Q - mu_) @ Mw); S = V.l2((S - mu_) @ Mw)
        if "-itq" in base:
            nb = int(base.split("-itq")[1].rstrip("a"))
            itq = V.ITQ(nb).fit(S[isdev])
            Q = V.l2(itq.project(Q)); X = np.where(itq.project(X) > 0, 1.0, -1.0) / np.sqrt(nb); bpe = nb // 8
        if "-pq" in base or "-pca" in base:
            # compression fitted on DEV SCOPe domains + 100k random AFDB entries (unlabelled database entries)
            ri = np.sort(np.random.default_rng(7).choice(NA, 100000, replace=False))
            Tr = np.vstack([S[isdev], np.hstack([V.l2(np.asarray(t0a[ri], np.float32)), np.sqrt(w) * z3f(z3a[ri])])]).astype(np.float32)
            if "-pq" in base:
                import faiss
                M = int(base.split("-pq")[1]); pq = faiss.ProductQuantizer(768, M, 8); pq.train(Tr)
                Y = np.empty_like(X)
                for i in range(0, len(X), 200000): Y[i:i + 200000] = pq.decode(pq.compute_codes(np.ascontiguousarray(X[i:i + 200000])))
                X = Y; bpe = M
            else:
                d = int(base.split("-pca")[1].split("i8")[0]); mu = Tr.mean(0)
                _, _, Vt = np.linalg.svd(Tr - mu, full_matrices=False); Pm = Vt[:d].T
                Xp = (X - mu) @ Pm; c = np.percentile(np.abs((Tr - mu) @ Pm), 99.9)
                X = np.clip(np.round(Xp / c * 127), -127, 127) * (c / 127); Q = (Q - mu) @ Pm; bpe = d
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


def csls_bias(Xg):
    """r_t = mean of the k largest similarities of t to a fixed random reference sample of the database, times a"""
    rs = np.random.default_rng(0).choice(Xg.shape[0], min(a.csls_ref, Xg.shape[0]), replace=False)
    R = Xg[cp.asarray(rs)]; bias = cp.zeros(Xg.shape[0], cp.float32)
    for c0 in range(0, Xg.shape[0], 4096):
        S = (Xg[c0:c0 + 4096] @ R.T).astype(cp.float32)
        bias[c0:c0 + 4096] = cp.sort(cp.partition(S, S.shape[1] - a.csls_k - 1, axis=1)[:, -a.csls_k - 1:], axis=1)[:, :-1].mean(1)  # drop the top one (self, if sampled)
    return bias * a.csls_a


def two_level(sel, coarse, fine, frac):
    """phase-1 fallback: coarse codes over all entries -> top M = max(KMAX, frac * N) -> rerank with full vectors"""
    Qc, Xc, bpe = build(coarse, sel); Qcg = cp.asarray(Qc.astype(np.float16)); Xcg = cp.asarray(Xc); del Xc
    N = Xcg.shape[0]; M = max(KMAX, int(np.ceil(frac * N)))
    topc = topk_scores(Qcg, Xcg, csls_bias(Xcg) if "+csls" in coarse else None, M)
    del Qcg, Xcg; cp.get_default_memory_pool().free_all_blocks()
    Qf, Xf, _ = build(fine, sel); Qfg = cp.asarray(Qf.astype(np.float16)); Xfg = cp.asarray(Xf); del Xf
    bf = csls_bias(Xfg) if "+csls" in fine else cp.zeros(N, cp.float32)
    out = np.zeros((len(qidx), KMAX), np.int64); bq = max(1, int(2e8 // (M * Xfg.shape[1])))
    for q0 in range(0, len(qidx), bq):
        ids = cp.asarray(topc[q0:q0 + bq]); C = Xfg[ids]                       # (b, M, d)
        sc = cp.einsum("bmd,bd->bm", C.astype(cp.float32), Qfg[q0:q0 + bq].astype(cp.float32)) - bf[ids]
        o = cp.argsort(-sc, axis=1)[:, :KMAX]; out[q0:q0 + bq] = cp.asnumpy(cp.take_along_axis(ids, o, 1))
        del C, sc
    del Qfg, Xfg, bf; cp.get_default_memory_pool().free_all_blocks()
    return out, bpe + 4, M


_BC = {}
def build_cached(m, sel):
    k = (m, len(sel), int(sel[:1].sum()) if len(sel) else -1)
    if k not in _BC: _BC.clear(); _BC[k] = build(m, sel)
    return _BC[k]


def ivf_search(sel, nlist, nprobe, fine, size):
    """S2 (owner 2026-12-16, scalability): inverted-file search. k-means (cosine, nlist lists, trained on <= 262,144 rows)
    over the fine vectors of the whole database; a query scores the centroids, scans only the members of its nprobe best
    lists (exact fine score - CSLS bias), and keeps the top KMAX. Returns top, bytes/entry, mean fraction of N scanned,
    ms/query of the GPU search (python loop; a lower bound for an engine kernel is the scanned fraction x flat scan)."""
    Q, X, bpe = build_cached(fine, sel); Qg = cp.asarray(Q.astype(np.float16)); Xg = cp.asarray(X); N = Xg.shape[0]
    rs = np.random.default_rng(11); tr = cp.asarray(np.sort(rs.choice(N, min(N, 262144), replace=False)))
    T = Xg[tr].astype(cp.float32); C = T[cp.asarray(rs.choice(T.shape[0], nlist, replace=False))].copy()
    for it in range(15):
        a_ = cp.empty(T.shape[0], cp.int64)
        for c0 in range(0, T.shape[0], 65536): a_[c0:c0 + 65536] = cp.argmax(T[c0:c0 + 65536] @ C.T, axis=1)
        Cn = cp.zeros_like(C); cp.add.at(Cn, a_, T); cnt = cp.bincount(a_, minlength=nlist)
        emp = cnt == 0; Cn[emp] = C[emp]; C = Cn / cp.maximum(cp.linalg.norm(Cn, axis=1, keepdims=True), 1e-9)
    Ch = C.astype(cp.float16); asg = cp.empty(N, cp.int64)
    for c0 in range(0, N, 500000): asg[c0:c0 + 500000] = cp.argmax(Xg[c0:c0 + 500000] @ Ch.T, axis=1)
    order = cp.argsort(asg); off = cp.concatenate([cp.zeros(1, cp.int64), cp.cumsum(cp.bincount(asg, minlength=nlist))])
    offh = cp.asnumpy(off); orderh = order
    bf = csls_bias(Xg) if "+csls" in fine else cp.zeros(N, cp.float32)
    out = np.zeros((len(qidx), KMAX), np.int64); scanned = 0; cp.cuda.Device().synchronize(); t0_ = time.time()
    CS = cp.asnumpy(cp.argsort(-(Qg @ Ch.T).astype(cp.float32), axis=1)[:, :nprobe])
    for qi in range(len(qidx)):
        ids = cp.concatenate([orderh[offh[l]:offh[l + 1]] for l in CS[qi]]); scanned += int(ids.shape[0])
        sc = (Xg[ids] @ Qg[qi]).astype(cp.float32) - bf[ids]; k = min(KMAX, int(ids.shape[0]))
        o = cp.argsort(-sc)[:k]; row = cp.asnumpy(ids[o]); out[qi, :k] = row
        if k < KMAX: out[qi, k:] = -1   # padding; dumped as middle2's PAD
    cp.cuda.Device().synchronize(); ms = 1000 * (time.time() - t0_) / len(qidx)
    extra = {"nlist": nlist, "nprobe": nprobe, "scanned_frac": scanned / len(qidx) / N, "ms_per_query_python": ms,
             "list_size_max": int((off[1:] - off[:-1]).max()), "list_size_mean": float(N / nlist)}
    if os.environ.get("S2_DELTA") == "1":   # representative + member-delta layout, real compressed bytes (zstd -3)
        import zstandard as zs
        itq = V.ITQ(512).fit(np.asarray(Xg[tr[:65536]].astype(cp.float32).get()))
        def code(Z): return np.packbits(itq.project(np.asarray(Z, np.float32)) > 0, axis=1)
        cc = code(cp.asnumpy(C)); raw = 0; dz = 0; rz = 0; cz = zs.ZstdCompressor(level=3)
        for c0 in range(0, N, 1000000):
            ii = cp.asnumpy(order[c0:c0 + 1000000]); m_ = code(cp.asnumpy(Xg[cp.asarray(ii)].astype(cp.float32))); d_ = m_ ^ cc[cp.asnumpy(asg[cp.asarray(ii)])]
            raw += m_.nbytes; rz += len(cz.compress(m_.tobytes())); dz += len(cz.compress(d_.tobytes()))
        extra.update({"codes_raw_bytes_per_entry": raw / N, "codes_zstd_bytes_per_entry": rz / N, "delta_zstd_bytes_per_entry": dz / N,
                      "centroid_code_bytes_per_entry": cc.nbytes / N})
    del Qg, Xg, bf; cp.get_default_memory_pool().free_all_blocks()
    return out, bpe + 4 + 8.0 / 8, extra


def recall(top, chunk=1024):
    """vectorised: recall of exclusive positives within the first B rows of top (ids < NS are SCOPe entries)"""
    famc = np.unique(fam, return_inverse=True)[1]; sfc = np.unique(sf, return_inverse=True)[1]; foc = np.unique(fold, return_inverse=True)[1]
    npos = {"family": np.array([len(p[0]) for p in pos_lists]), "superfamily": np.array([len(p[1]) for p in pos_lists]),
            "fold": np.array([len(p[2]) for p in pos_lists])}
    acc = {lv: np.zeros((len(qidx), len(BUD))) for lv in npos}
    bi = np.array(BUD) - 1
    for q0 in range(0, len(qidx), chunk):
        T = top[q0:q0 + chunk]; ok = (T >= 0) & (T < NS); Ti = np.where(ok, T, 0); q = qidx[q0:q0 + chunk, None]
        tf, ts, to = famc[Ti], sfc[Ti], foc[Ti]
        m = {"family": ok & (tf == famc[q]) & (Ti != q), "superfamily": ok & (ts == sfc[q]) & (tf != famc[q]),
             "fold": ok & (to == foc[q]) & (ts != sfc[q])}
        for lv, M in m.items(): acc[lv][q0:q0 + chunk] = np.cumsum(M, axis=1, dtype=np.int32)[:, bi]
    res = {}
    for lv in npos:
        k = npos[lv] > 0; res[lv] = [float(x) for x in (acc[lv][k] / npos[lv][k, None]).mean(0)]
    return res


results = json.load(open(a.out)) if os.path.exists(a.out) else {"budgets": BUD, "n_queries": int(len(qidx)), "runs": {}}
def dump_qs():
    if not a.dump_exclude: return np.sort(np.random.default_rng(a.dump_seed).choice(len(qidx), min(a.dump_n, len(qidx)), replace=False))
    ex = set(np.load(a.dump_exclude)["qsel"].tolist()); perm = np.random.default_rng(a.dump_seed).permutation(len(qidx))
    return np.sort(np.array([i for i in perm if qidx[i] not in ex][:a.dump_n]))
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
        if m.startswith("ivf"):   # ivf<NLIST>p<NPROBE>:<FINE>, e.g. ivf16384p64:sum0.5+csls (S2)
            spec, fine = m[3:].split(":", 1); nl, npb = spec.split("p")
            top, bpe, ex = ivf_search(sel, int(nl), int(npb), fine, size); r = recall(top)
            if a.dump_top:
                qs = dump_qs(); rows = top[qs]; glob_ids = np.where(rows < NS, -1 - rows, sel[np.maximum(rows - NS, 0)])
                glob_ids[rows < 0] = -(1 << 40)
                np.savez(a.dump_top + f".{m}@{size}.npz", qsel=qidx[qs], top=glob_ids)
            results["runs"][tag] = {"method": m, "size": size, "n_db": int(NS + len(sel)), "bytes_per_entry": bpe, "recall": r,
                                    "secs": round(time.time() - t, 1), **ex}
            print(tag, "N", NS + len(sel), ex, {lv: ["%.3f" % x for x in v] for lv, v in r.items()}, flush=True)
            json.dump(results, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
            continue
        if m.startswith("2lvl:"):   # 2lvl:COARSE>FINE@FRAC, e.g. 2lvl:sum0.5-itq512a+csls>sum0.5+csls@0.001
            spec, frac = m[5:].split("@"); coarse, fine = spec.split(">")
            top, bpe, M = two_level(sel, coarse, fine, float(frac)); r = recall(top)
            if a.dump_top:   # same query subset and id convention as the single-level dump below
                qs = dump_qs()
                rows = top[qs]; glob_ids = np.where(rows < NS, -1 - rows, sel[np.maximum(rows - NS, 0)])
                np.savez(a.dump_top + f".{m}@{size}.npz", qsel=qidx[qs], top=glob_ids)
            results["runs"][tag] = {"method": m, "size": size, "n_db": int(NS + len(sel)), "bytes_per_entry": bpe, "rerank_M": int(M),
                                    "recall": r, "secs": round(time.time() - t, 1)}
            print(tag, "N", NS + len(sel), "M", M, {lv: ["%.3f" % x for x in v] for lv, v in r.items()}, "%.0fs" % (time.time() - t), flush=True)
            json.dump(results, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
            continue
        try:
            Q, X, bpe = build(m, sel)
        except Exception as ex:
            print("FAILED build", tag, repr(ex), flush=True); continue
        Qg = cp.asarray(Q.astype(np.float16)); Xg = cp.asarray(X); del X
        bias = csls_bias(Xg) if "+csls" in m else None
        top = topk_scores(Qg, Xg, bias, KMAX)
        if a.dump_top:
            # fixed random subset of TEST queries; database rows: < NS = SCOPe (names order), >= NS = AFDB row sel[i - NS]
            qs = dump_qs()
            rows = top[qs]; glob_ids = np.where(rows < NS, -1 - rows, sel[np.maximum(rows - NS, 0)])
            np.savez(a.dump_top + f".{m}@{size}.npz", qsel=qidx[qs], top=glob_ids)   # AFDB rows >= 0, SCOPe as -1 - index
        r = recall(top)
        results["runs"][tag] = {"method": m, "size": size, "n_db": int(NS + len(sel)), "bytes_per_entry": bpe,
                                "recall": r, "secs": round(time.time() - t, 1)}
        print(tag, "N", NS + len(sel), {lv: ["%.3f" % x for x in v] for lv, v in r.items()}, "%.0fs" % (time.time() - t), flush=True)
        del Qg, Xg, bias; cp.get_default_memory_pool().free_all_blocks()
        json.dump(results, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
