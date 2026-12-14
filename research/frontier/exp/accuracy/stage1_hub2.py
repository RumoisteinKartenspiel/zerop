"""Cheaper hubness fixes for Stage 1: (a) global centring of the 512-D vectors (1 global vector, 0 B/entry);
(b) r_t estimated against a random sample of the DB (what a 54M build could afford); (c) centring + CSLS."""
import numpy as np, common as C
exec(open("stage1_recall.py").read().split("Sq = S[q]")[0])
Sq = S[q]
show("cosine (stock)", Sq)
r200 = np.sort(S, 1)[:, -200:].mean(1)
show("CSLS k=200 full", Sq - 0.5 * r200[None, :])
mu = T0.mean(0)
for lam in (0.5, 1.0):
    Tc = T0 - lam * mu; Tc /= np.linalg.norm(Tc, axis=1, keepdims=True)
    Sc = Tc[q] @ Tc.T; Sc[np.arange(len(q)), q] = -np.inf
    show(f"centred lam={lam}", Sc)
rng = np.random.default_rng(1)
for frac in (0.5, 0.1, 0.02):
    samp = rng.choice(C.N, int(C.N * frac), replace=False); k = max(2, int(round(200 * frac)))
    Ss = T0 @ T0[samp].T; Ss[samp, np.arange(len(samp))] = -np.inf
    r = np.sort(Ss, 1)[:, -k:].mean(1)
    show(f"CSLS r_t from {frac:.0%} sample k={k}", Sq - 0.5 * r[None, :])
    print("   corr with full r_t %.3f" % np.corrcoef(r, r200)[0, 1])
