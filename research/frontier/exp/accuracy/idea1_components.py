"""Idea 1+5: offline re-combination of per-hit score components and per-query calibration.
Tune on half-A queries, report on half-B queries of the 2,000 subset (stock on same queries alongside)."""
import sys, itertools, numpy as np, common as C
run = sys.argv[1] if len(sys.argv) > 1 else "runs/sub"
d = C.load_run(run)
q = d["q"]; A = C.HALF[q] == "A"; B = ~A
s1d, L, T, cos, lq, lt, fwd = d["s1d"], d["lddt"], d["tm"], d["cos"], d["lq"], d["lt"], d["fwd"]
stock = d["s"]
# reproduce stock from components
rep = np.where(s1d > 0, s1d * np.sqrt(np.clip(L, 0, None) * np.clip(T, 0, None)), 0)
print("max |stock-rep|", np.abs(stock - rep).max(), "frac s1d<=0", (s1d <= 0).mean())
def ev(score, m): return C.evaluate(q, d["t"], score, m)
def row(name, score):
    a, b = ev(score, A), ev(score, B)
    print("%-40s A %s | B %s" % (name, C.short(a), C.short(b)), flush=True); return C.vec(a), C.vec(b)
row("stock", stock)
pos = np.clip(s1d, 0, None)
for a, b, c in [(1, .5, .5), (1, 1, 1), (1, 1, 0), (1, 0, 1), (1, .75, .75), (1, .25, .25), (1, 1, .5), (1, .5, 1), (1, 0.5, 0)]:
    row(f"s1d^{a} lddt^{b} tm^{c}", pos ** a * np.clip(L, 0, None) ** b * np.clip(T, 0, None) ** c)
for w in [0.0, 0.5, 1, 2]:
    row(f"stock*(cos)^{w}", stock * np.clip(cos, 1e-6, None) ** w)
for name, nrm in [("sqrt(lq*lt)", np.sqrt(lq * lt)), ("min", np.minimum(lq, lt)), ("lq", lq), ("log", np.log(lq * lt))]:
    row(f"stock/{name}", stock / nrm)
    row(f"stock/{name}^0.5", stock / np.sqrt(nrm))
# per-query calibration (does not change ROC5): z-score vs tail
def tailz(sc, lo=50, hi=1000, robust=True):
    o = -np.sort(-sc, 1)[:, lo:hi]
    if robust:
        med = np.median(o, 1, keepdims=True); mad = np.median(np.abs(o - med), 1, keepdims=True) * 1.4826 + 1e-3
        return (sc - med) / mad
    return (sc - o.mean(1, keepdims=True)) / (o.std(1, keepdims=True) + 1e-3)
for lo in [20, 50, 100, 200]:
    row(f"tailz_robust(lo={lo})", tailz(stock, lo))
    row(f"tailz_meanstd(lo={lo})", tailz(stock, lo, robust=False))
row("stock/top1", stock / (stock.max(1, keepdims=True) + 1e-6))
row("stock - mean(top10..100)", stock - (-np.sort(-stock, 1)[:, 10:100]).mean(1, keepdims=True))
row("stock/selfscore-ish lq", stock / lq)
# z of s1d (1D) and then 3D factor
z1 = tailz(s1d, 50)
row("tailz(s1d)*sqrt(lddt*tm)", np.where(s1d > 0, z1, 0) * np.sqrt(np.clip(L, 0, None) * np.clip(T, 0, None)))
