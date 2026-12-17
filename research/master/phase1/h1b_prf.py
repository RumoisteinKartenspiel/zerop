"""H4 test T1 (owner 2026-12-17, 1 B hypotheses): pseudo-relevance feedback (PSI-BLAST / Rocchio idea in vector space),
zero learned parameters. First pass = M1 (t0 + CSLS) or M2 (t0 + 0.5 z3 + CSLS) Stage-1 score; query becomes
q' = l2(x_q + beta * mean of the x of its top-m first-pass hits); second scan score cos(q', x_t) - a * r_t (same r_t).
Only the query vector changes, so the database side, its bytes and the 1 B index are untouched (one extra scan/query).

usage:
  h1b_prf.py dev OUT.json                       grid beta x m on SCOPe DEV queries, Stage-1-only exclusive ROC5
  h1b_prf.py cands scope SPACE BETA M K OUT.tsv  candidate lists (query<TAB>target, best first) for all 11,211 SCOPe40
  h1b_prf.py cands cath  SPACE BETA M K OUT.tsv  same for all 30,744 CATH S40 domains (h_cath order)
SPACE: m1 (t0) | m2 (t0 + sqrt(0.5) z3). CSLS a = 0.5, k = 50 (M1 constants, not retuned). BETA 0 = control."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin")
import vecs as V
A, KC = 0.5, 50


def gpu():
    if os.environ.get("H1B_CPU"): return None
    try:
        import cupy as cp
        cp.zeros(1); return cp
    except Exception:
        return None


def space_scope(space):
    names = [l.split("\t")[1].replace(".pdb", "") for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")]
    t0 = V.scope_tier0(names)
    if space == "m1": return names, t0.astype(np.float32)
    z3 = V.Z3Model.load("/home/noahh/frontier_testbed/zerop_master/phase1/z3model_dev.npz").transform(V.scope_3di(names))
    return names, np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float32)


def space_cath(space):
    H = "/home/noahh/frontier_testbed/zerop_master/h_cath/data/"
    names = open(H + "set.names.txt").read().split()
    t0 = V.l2(np.fromfile(H + "db/cath40.tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32))
    if space == "m1": return names, t0
    look = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(H + "fsdb/cath40.lookup")}
    ss = V.read_fsdb(H + "fsdb/cath40_ss")
    z3 = V.Z3Model.load("/home/noahh/frontier_testbed/zerop_master/phase1/z3model_dev.npz").transform([ss[look[n]] for n in names])
    return names, np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float32)


def run(X, qidx, beta, m, K, cp, chunk=2048):
    """returns (top indices [nq, K], scores [nq, K]) of the PRF second pass (beta 0 = first pass) for query rows qidx."""
    xp = cp or np
    Xd = xp.asarray(X); n = len(X)
    rt = xp.zeros(n, xp.float32)
    for i in range(0, n, chunk):   # CSLS r_t over the whole DB (self excluded)
        S = Xd[i:i + chunk] @ Xd.T; r = xp.arange(S.shape[0]); S[r, i + r] = -xp.inf
        rt[i:i + chunk] = xp.sort(xp.partition(S, n - KC, axis=1)[:, n - KC:], axis=1).mean(1)
    TI, TS = [], []
    for i in range(0, len(qidx), chunk):
        qi = xp.asarray(qidx[i:i + chunk]); r = xp.arange(len(qi))
        S = Xd[qi] @ Xd.T - A * rt[None, :]; S[r, qi] = -xp.inf
        if beta > 0:
            top = xp.argpartition(-S, m, axis=1)[:, :m]
            q2 = Xd[qi] + beta * Xd[top].mean(1)
            q2 /= xp.linalg.norm(q2, axis=1, keepdims=True)
            S = q2 @ Xd.T - A * rt[None, :]; S[r, qi] = -xp.inf
        ti = xp.argpartition(-S, K, axis=1)[:, :K]
        ts = xp.take_along_axis(S, ti, 1); o = xp.argsort(-ts, axis=1)
        ti, ts = xp.take_along_axis(ti, o, 1), xp.take_along_axis(ts, o, 1)
        TI.append(cp.asnumpy(ti) if cp else ti); TS.append(cp.asnumpy(ts) if cp else ts)
    return np.vstack(TI), np.vstack(TS)


def main():
    cp = gpu(); mode = sys.argv[1]
    if mode == "dev":
        import zeval
        out = sys.argv[2]; E = zeval.scope_evaluator("dev"); res = {}
        for space in ("m1", "m2"):
            names, X = space_scope(space); ix = {n: i for i, n in enumerate(names)}
            qidx = np.array([ix[q] for q in E.queries])
            for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
                for m in ((1,) if beta == 0 else (3, 5, 10, 20)):
                    t = time.time(); ti, ts = run(X, qidx, beta, m, 1000, cp)
                    hits = {q: [(names[j], float(s)) for j, s in zip(ti[k], ts[k])] for k, q in enumerate(E.queries)}
                    r = E.eval_hits(hits)["summary"]["excl"]
                    key = f"{space}_b{beta}_m{m}"; res[key] = {lv: r[lv]["roc5"] for lv in zeval.LEVELS}
                    res[key]["s"] = time.time() - t; print(key, res[key], flush=True)
        best = {}
        for space in ("m1", "m2"):
            ks = [k for k in res if k.startswith(space) and "_b0.0_" not in k]
            b = max(ks, key=lambda k: res[k]["superfamily"] + res[k]["fold"]); best[space] = b
        res["_best_by_dev_sf_plus_fold"] = best; json.dump(res, open(out, "w"), indent=1); print("best", best)
    elif mode == "cands":
        bench, space, beta, m, K, out = sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
        names, X = (space_scope if bench == "scope" else space_cath)(space)
        t = time.time(); ti, _ = run(X, np.arange(len(names)), beta, m, K, cp)
        with open(out + ".tmp", "w") as f:
            for i, n in enumerate(names): f.write("".join(f"{n}\t{names[j]}\n" for j in ti[i]))
        os.replace(out + ".tmp", out); print("wrote", out, len(names), "%.1fs" % (time.time() - t))
        json.dump({"bench": bench, "space": space, "beta": beta, "m": m, "K": K, "n": len(names), "stage1_prf_s": time.time() - t,
                   "gpu": cp is not None}, open(out + ".json", "w"))


if __name__ == "__main__":
    main()
