"""Phase 1 follow-up: supervised linear metric on the summed vector, fitted on DEV folds only.
x = [t0, sqrt(w) z3] (unit parts) -> WCCN: (Sw + lam I)^(-1/2) (x - mu), Sw = within-superfamily covariance on DEV
domains -> L2. Report TEST recall (SCOPe40 only) for several lam, with and without CSLS (k=50 over the DB)."""
import sys, numpy as np
sys.path.insert(0, "."); import vecs as V
names = V.scope_names(); dev = V.scope_split(); isdev = np.array([n in dev for n in names])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(x.split(".")[:3]) for x in fam]); fold = np.array([".".join(x.split(".")[:2]) for x in fam])
t0 = V.l2(V.scope_tier0(names).astype(np.float32)); z3 = np.load("/dev/shm/zerop_master/p1/z3_scope.npy").astype(np.float32)
X = np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float64)
uni = set(open("/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_all.txt").read().split()); inu = np.array([n in uni for n in names])
q = np.where(~isdev & inu)[0]; BUD = [1000, 5000]
def recall(E, csls=0.0):
    S = E[q] @ E.T
    if csls:
        St = E @ E.T; np.fill_diagonal(St, -np.inf); rt = np.sort(St, 1)[:, -50:].mean(1); S = S - csls * rt[None, :]
    S[np.arange(len(q)), q] = -np.inf; S[:, ~inu] = -np.inf
    o = np.argsort(-S, 1)[:, :max(BUD)]
    out = {}
    for lv, (A, Bb) in {"family": (fam, None), "superfamily": (sf, fam), "fold": (fold, sf)}.items():
        P = (A[o] == A[q][:, None]) & ((Bb[o] != Bb[q][:, None]) if Bb is not None else True)
        n = np.array([((A == A[i]) & inu & ((Bb != Bb[i]) if Bb is not None else True)).sum() - (1 if Bb is None else 0) for i in q])
        cs = np.cumsum(P, 1); ok = n > 0
        out[lv] = [float((cs[ok, b - 1] / n[ok]).mean()) for b in BUD]
    return {k: "/".join(f"{v[i]:.3f}" for v in out.values()) for i, k in enumerate(BUD) for _ in [0]}
def fit(D, g, lam):
    mu = D.mean(0); C = np.zeros((D.shape[1], D.shape[1]))
    for s_ in np.unique(g):
        m = g == s_
        if m.sum() > 1: Y = D[m] - D[m].mean(0); C += Y.T @ Y
    C /= len(D); ev, U = np.linalg.eigh(C)
    return mu, U @ np.diag(1 / np.sqrt(ev + lam * ev.max())) @ U.T

if __name__ == "__main__":
    print("base", recall(V.l2(X.astype(np.float32))), "csls", recall(V.l2(X.astype(np.float32)), 0.5), flush=True)
    D = X[isdev]; mu = D.mean(0); g = sf[isdev]
    C = np.zeros((X.shape[1], X.shape[1]))
    for s_ in np.unique(g):
        m = g == s_
        if m.sum() > 1: Y = D[m] - D[m].mean(0); C += Y.T @ Y
    C /= len(D)
    ev, U = np.linalg.eigh(C)
    for lam in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
        lr = lam * ev.mean() * X.shape[1] / X.shape[1]
        W = U @ np.diag(1 / np.sqrt(ev + lam * ev.max())) @ U.T
        E = V.l2(((X - mu) @ W).astype(np.float32))
        print(f"lam {lam}", recall(E), "csls", recall(E, 0.5), flush=True)
