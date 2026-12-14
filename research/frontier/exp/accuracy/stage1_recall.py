"""Stage-1 shortlist recall@K (K=1000) of family / superfamily(excl fam) / fold(excl sf) positives on subset half B (and A),
for stock cosine vs. unsupervised alternatives: CSLS hubness correction, average query expansion (AQE), alpha-QE."""
import numpy as np, common as C
T0 = np.fromfile(C.P + "set.tier0.bin", np.float32).reshape(C.N, 512)
names_set = open(C.P + "set.names.txt").read().split(); assert names_set == C.names
T0 = T0.astype(np.float16).astype(np.float32)        # DB stores fp16
S = T0 @ T0.T; np.fill_diagonal(S, -np.inf)
q = C.SUB; A = C.HALF[q] == "A"; B = ~A
def recall(Sq, K=1000):
    top = np.argpartition(-Sq, K, axis=1)[:, :K]
    qq = q[:, None]; res = {}
    for m, nm in ((A, "A"), (B, "B")):
        tq = top[m]; qm = qq[m]
        fam = (C.FAM[tq] == C.FAM[qm]).sum(); sf = ((C.SF[tq] == C.SF[qm]) & (C.FAM[tq] != C.FAM[qm])).sum()
        fo = ((C.FOLD[tq] == C.FOLD[qm]) & (C.SF[tq] != C.SF[qm])).sum()
        qs = q[m]
        tf = (C.cF[C.FAM[qs]] - 1).sum(); ts = (C.cS[C.SF[qs]] - C.cF[C.FAM[qs]]).sum(); to = (C.cO[C.FOLD[qs]] - C.cS[C.SF[qs]]).sum()
        res[nm] = "%.3f/%.3f/%.3f" % (fam / tf, sf / ts, fo / to)
    return res
def show(nm, Sq): r = recall(Sq); print("%-30s A %s | B %s" % (nm, r["A"], r["B"]), flush=True)
Sq = S[q]
show("cosine (stock)", Sq)
for k in (10, 50):
    r = np.sort(S, 1)[:, -k:].mean(1)
    show(f"CSLS k={k}", 2 * Sq - r[q][:, None] - r[None, :])
    show(f"cos - r_t k={k}", Sq - r[None, :])
for m in (1, 3, 5, 10):
    top = np.argsort(-Sq, 1)[:, :m]
    qe = T0[q] + T0[top].sum(1); qe /= np.linalg.norm(qe, axis=1, keepdims=True)
    Sqe = qe @ T0.T; Sqe[np.arange(len(q)), q] = -np.inf
    show(f"AQE m={m}", Sqe)
for K in (2000, 3000):
    print("cosine recall@%d" % K, recall(Sq, K))
