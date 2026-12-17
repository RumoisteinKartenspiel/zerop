"""H9 test T3 (owner 2026-12-17, 1 B hypotheses; CPU only, from existing data). Three questions:
 (a) How many true homologs (0p TM >= 0.5, exhaustive truth of e_paired.py) does a query have at 0.5 M / 5 M / 7.5 M?
     If they outgrow K = 1,000, P@1000 / R@1000 at fixed K must change with N for every method (ceiling, not failure).
 (b) Per-query extreme-value tail fit of Stage-1 scores (M1 space, t0 cosine) on SCOPe40: fit an exponential tail
     P(S > s) = p0 exp(-lam (s - u)) to the different-fold scores of a random half of the targets, predict the number of
     different-fold hits above s in the other half; observed / expected at E = 0.1, 1, 10 (calibration).
 (c) N-independence: fit the tail per query on a random 0.5 M AFDB sample, predict counts above s in all 7.5 M entries
     (E scaled by N); observed / expected at E = 1, 10, 100 (true homologs inflate 'observed', so the ratio is an upper bound).
usage: h1b_scale_stats.py OUT.json"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
out = sys.argv[1]; res = {"protocol": __doc__}
names = V.scope_names(); qn = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]; qs = set(qn)


def truth(files):
    T = {q: set() for q in qn}
    for f in files:
        for l in open(f):
            p = l.split("\t", 6)
            if p[0] in qs and p[1] != p[0] and float(p[4]) >= 0.5: T[p[0]].add(p[1])
    return T


# (a) true homologs per query vs N (AFDB part only, so the 11 k SCOPe part does not dilute the N effect)
base = [SH + "/p8s_500000/dense_truth50k.tsv"]
sets = {"0.5M": base, "5M": base + [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, 10)],
        "7.5M": base + [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, 15)]}
a = {}
for k, fs in sets.items():
    if not all(os.path.exists(f) for f in fs): a[k] = "missing truth files"; continue
    T = truth(fs); n = np.array([sum(1 for t in T[q] if t.startswith("AF-")) for q in qn])
    a[k] = {"mean": float(n.mean()), "median": float(np.median(n)), "p90": float(np.percentile(n, 90)),
            "frac_gt_100": float((n > 100).mean()), "frac_gt_1000": float((n > 1000).mean()),
            "P@1000_ceiling": float(np.minimum(n, 1000).mean() / 1000), "R@1000_ceiling": float(np.mean(np.minimum(1, 1000 / np.maximum(n, 1))[n > 0])),
            "queries_with_truth": int((n > 0).sum())}
    print("a", k, a[k], flush=True)
a["note"] = ("0.5 M truth = dense top-50,000 of the 0.5 M run (complete for TM >= 0.5 in practice); 5 M / 7.5 M add exhaustive "
             "chunks of the remaining entries. Ceilings: best possible P@1000 / R@1000 given the number of true homologs.")
res["a_true_homologs_vs_N"] = a


def tail_fit(bg, q=0.99):
    """exponential tail above the q-quantile of the background scores: returns (u, p0, lam)."""
    u = np.quantile(bg, q); x = bg[bg > u] - u
    return u, len(x) / len(bg), 1.0 / max(x.mean(), 1e-6)


def thresh(u, p0, lam, N, E):
    """score s with expected count N * p0 * exp(-lam (s - u)) == E"""
    return u + np.log(N * p0 / E) / lam


# (b) SCOPe40 calibration, TEST queries, M1 space
sys.path.insert(0, W + "/bin"); import zeval
Ev = zeval.scope_evaluator("test"); allnames = [l.split("\t")[1].replace(".pdb", "") for l in open(SH + "/fs_scope/db.lookup")]
X = V.scope_tier0(allnames).astype(np.float32); ix = {n: i for i, n in enumerate(allnames)}
fold = np.array([Ev.fold.get(n, "?") for n in allnames]); rng = np.random.default_rng(0); half = rng.random(len(allnames)) < 0.5
b = {E: [0.0, 0.0] for E in (0.1, 1.0, 10.0)}; nq = 0
for q in Ev.queries:
    i = ix[q]; s = X @ X[i]; bgmask = (fold != fold[i]); bgmask[i] = False
    A_, B_ = s[bgmask & half], s[bgmask & ~half]
    if len(A_) < 1000 or len(B_) < 1000: continue
    u, p0, lam = tail_fit(A_); nq += 1
    for E in b:
        th = thresh(u, p0, lam, len(B_), E); b[E][0] += (B_ > th).sum(); b[E][1] += E
res["b_scope_calibration"] = {"queries": nq, **{f"E={E}": {"observed": float(o), "expected": float(e), "ratio": float(o / e)} for E, (o, e) in b.items()}}
print("b", res["b_scope_calibration"], flush=True)

# (c) fit on 0.5 M random AFDB entries, predict counts in all 7.5 M (t0 cosine, SCOPe TEST set-A queries)
t = time.time()
T0 = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(-1, 512); NA = len(T0)
Q = V.scope_tier0(qn).astype(np.float32)
S = np.empty((len(qn), NA), np.float16)
for c in range(0, NA, 500000):
    blk = np.asarray(T0[c:c + 500000], np.float32); blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-9)
    S[:, c:c + len(blk)] = (Q @ blk.T).astype(np.float16)
sub = np.random.default_rng(1).choice(NA, 500000, replace=False)
c_ = {E: [0.0, 0.0] for E in (1.0, 10.0, 100.0)}
for k in range(len(qn)):
    sk = S[k].astype(np.float32); u, p0, lam = tail_fit(sk[sub])
    for E in c_:
        th = thresh(u, p0, lam, NA, E); c_[E][0] += (sk > th).sum(); c_[E][1] += E
res["c_fit_0.5M_predict_7.5M"] = {"queries": len(qn), "entries": int(NA), "seconds": time.time() - t,
                                  **{f"E={E}": {"observed": float(o), "expected": float(e), "ratio": float(o / e)} for E, (o, e) in c_.items()}}
print("c", res["c_fit_0.5M_predict_7.5M"], flush=True)
json.dump(res, open(out, "w"), indent=1)
