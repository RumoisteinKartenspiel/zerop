"""Write --cands-tsv files for the CSLS Stage-1 shortlist (cos(q,t) - 0.5*r_t, r_t = mean cos of t to its 200 nearest DB entries).
usage: write_csls_cands.py sub|all K out.tsv"""
import sys, numpy as np, common as C
T0 = np.fromfile(C.P + "set.tier0.bin", np.float32).reshape(C.N, 512).astype(np.float16).astype(np.float32)
r = np.load(C.HERE + "tier0_rt_k200.npy")
which, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
qs = C.SUB if which == "sub" else np.arange(C.N)
with open(out, "w") as f:
    for b in range(0, len(qs), 500):
        qb = qs[b:b + 500]; Sq = T0[qb] @ T0.T - 0.5 * r[None, :]; Sq[np.arange(len(qb)), qb] = -np.inf
        top = np.argsort(-Sq, 1)[:, :K]
        for i, qi in enumerate(qb):
            f.write("".join(f"{C.names[qi]}\t{C.names[tj]}\n" for tj in top[i]))
