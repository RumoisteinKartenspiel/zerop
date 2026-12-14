"""Idea 2 (free variant): re-rank the hit list by Stage-1 cosine of each candidate to the query's top-k hits.
Only uses the 512-D vectors already stored (no extra storage, k x 1000 dot products per query)."""
import numpy as np, common as C
T0 = np.fromfile(C.P + "set.tier0.bin", np.float32).reshape(C.N, 512).astype(np.float16).astype(np.float32)
d = C.load_run("runs/sub"); q, t, s = d["q"], d["t"], d["s"]; A = C.HALF[q] == "A"; B = ~A
def row(name, sc):
    a, b = C.evaluate(q, t, sc, A), C.evaluate(q, t, sc, B)
    print("%-40s A %s | B %s" % (name, C.short(a), C.short(b)), flush=True)
row("stock", s)
o = np.argsort(-s, 1); sp = np.clip(s, 0, None)
Vt = T0[t]                                   # (nq,1000,512)
for k in (1, 3, 5, 10):
    nb = np.take_along_axis(t, o[:, :k], 1)  # (nq,k)
    w = np.take_along_axis(sp, o[:, :k], 1); w = w / (w.sum(1, keepdims=True) + 1e-9)
    cn = np.einsum("qcd,qkd->qck", Vt, T0[nb])           # cos(candidate, neighbour)
    z = (cn - cn.mean(1, keepdims=True)) / (cn.std(1, keepdims=True) + 1e-6)
    extra = (z * w[:, None, :]).sum(2)
    for alpha in (0.05, 0.1, 0.2, 0.4):
        # multiplicative boost keeps the absolute (calibrated) scale of stock scores
        row(f"cosQE k={k} a={alpha}", sp * np.exp(alpha * extra))
