"""Sweep CSLS-style hubness correction at Stage 1: score = cos(q,t) - beta * r_t, r_t = mean cos of t to its k nearest DB entries.
Tune (beta,k) on half A, write cands-tsv for the subset with the chosen setting."""
import sys, numpy as np, common as C
exec(open("stage1_recall.py").read().split("Sq = S[q]")[0])
Sq = S[q]
res = {}
for k in (10, 50, 200):
    r = np.sort(S, 1)[:, -k:].mean(1)
    for beta in (0.25, 0.5, 0.75, 1.0):
        rr = recall(Sq - beta * r[None, :]); res[(k, beta)] = rr
        print(f"k={k} beta={beta}  A {rr['A']} | B {rr['B']}", flush=True)
np.save("tier0_rt_k50.npy", np.sort(S, 1)[:, -50:].mean(1).astype(np.float32))
def write_cands(Sm, fn, K=1000):
    top = np.argsort(-Sm, 1)[:, :K]
    with open(fn, "w") as f:
        for i, qi in enumerate(q):
            for tj in top[i]:
                f.write(f"{C.names[qi]}\t{C.names[tj]}\n")
r50 = np.sort(S, 1)[:, -50:].mean(1)
write_cands(Sq - 0.5 * r50[None, :], "runs/cands_csls_k50_b05.tsv")
