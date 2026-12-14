"""Stock with a smaller Stage-1 K, emulated exactly from the K=1000 run (Stage-2/3 scores of a pair do not depend on the
candidate set): keep the K hits with highest Stage-1 cosine, drop the rest (score -> -inf, i.e. not reported)."""
import numpy as np, common as C
d = C.load_run("runs/sub"); q, t = d["q"], d["t"]; A = C.HALF[q] == "A"
Lr = np.load("lengths.npy")
for K in (300, 500, 700, 1000):
    rk = np.argsort(np.argsort(-d["cos"], 1, kind="stable"), 1)
    s = np.where(rk < K, d["s"], -1e9)
    s2 = np.where(rk < K, np.clip(d["s"], 0, None) / Lr[q][:, None] ** 0.25, -1e9)
    print(f"stock K={K}  A {C.short(C.evaluate(q, t, s, A))} | B {C.short(C.evaluate(q, t, s, ~A))} | B +Lq {C.short(C.evaluate(q, t, s2, ~A))}")
