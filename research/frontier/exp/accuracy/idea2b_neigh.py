"""Idea 2b: neighbourhood re-ranking that keeps the absolute score scale (so sens@FDR is not destroyed),
plus scalable variants: (i) DB graph truncated to each entry's top-K' hits (stored per entry),
(ii) on-the-fly: only the top-R candidates get neighbour scores (k*R extra alignments per query).
score' = top1(q) * (sn + alpha * extra),  sn = s/top1(q),  extra = weighted mean over q's top-k hits n of G(n,t)/top1(n)."""
import sys, numpy as np, scipy.sparse as sp, common as C
runname = sys.argv[1] if len(sys.argv) > 1 else "runs/sub"
Lr = np.load(C.HERE + "lengths.npy")
D = C.load_run("runs/all"); N = C.N
Dt, Ds = D["t"], np.clip(D["s"], 0, None)
rank_in_row = np.argsort(np.argsort(-Ds, 1, kind="stable"), 1)
def graph(Kp):
    m = rank_in_row < Kp
    G = sp.csr_matrix((Ds[m], (np.repeat(D["q"], Dt.shape[1]).reshape(Dt.shape)[m], Dt[m])), shape=(N, N))
    top1 = Ds.max(1); t1 = np.zeros(N); t1[D["q"]] = top1
    return sp.diags(1 / (t1 + 1e-6)) @ G
if runname == "runs/sub":
    d = C.load_run("runs/sub"); q, t, s = d["q"], d["t"], d["s"]
else:
    import engine; q, t, s = engine.read(runname)
A = C.HALF[q] == "A"; B = ~A
def row(name, sc):
    a, b = C.evaluate(q, t, sc, A), C.evaluate(q, t, sc, B)
    print("%-44s A %s | B %s" % (name, C.short(a), C.short(b)), flush=True); return C.vec(a), C.vec(b)
sp_ = np.clip(s, 0, None); top1 = sp_.max(1, keepdims=True) + 1e-6; sn = sp_ / top1
order = np.argsort(-s, 1)
def expand(Gm, k, alpha, R=1000):
    extra = np.zeros_like(sn)
    for i in range(len(q)):
        nb = t[i, order[i, :k]]; w = sn[i, order[i, :k]]
        cand = t[i, order[i, :R]]
        sub = Gm[nb][:, cand].toarray()
        extra[i, order[i, :R]] = (w[:, None] * sub).sum(0) / (w.sum() + 1e-9)
    return top1 * (sn + alpha * extra)
lq = Lr[q][:, None] ** 0.25
row("stock", s); row("stock/Lq^0.25", sp_ / lq)
res = {}
Gfull = graph(1000)
for k in (5, 10, 20):
    for alpha in (0.5, 1.0):
        sc = expand(Gfull, k, alpha); res[("full", k, alpha)] = row(f"full graph k={k} a={alpha}", sc)
        row(f"   ... /Lq^0.25", sc / lq)
for Kp in (20, 50, 100, 200):
    Gk = graph(Kp)
    sc = expand(Gk, 10, 1.0); row(f"graph top-{Kp} per entry k=10 a=1", sc); row("   ... /Lq^0.25", sc / lq)
for R in (20, 50, 100):
    for k in (5, 10):
        sc = expand(Gfull, k, 1.0, R=R); row(f"on-the-fly top-R={R} k={k} a=1", sc); row("   ... /Lq^0.25", sc / lq)
