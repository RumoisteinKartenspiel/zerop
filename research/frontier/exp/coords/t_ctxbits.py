"""Where do the bits go? Held-out bits per symbol grouped by previous-residue context (delta 0.8, kappa 0.2)."""
import evallib as E
import numpy as np, math
import codec as C, codec2 as C2
s = E.S(); N = len(s.names)
segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(N)]
pk = C.pack(s.ca, segs, s.seq)
pa = C.subset(pk, np.arange(0, N, 2)); pb = C.subset(pk, np.arange(1, N, 2))
Q = C.SphQ(0.8); lam = 0.2 * 0.64
m, _ = C2.train2(pa, Q, lam, use_pred=False)
e = C2.encode2(pb, Q, m, lam, 1, None, collect=True); st = e["stats"]
b = m.bits[st["c2"], st["cell"]]; c1 = st["c2"] // 7
print("mean bits/sym %.3f over %d symbols" % (b.mean(), len(b)))
cnt = np.bincount(c1, minlength=C.SPECIAL + 1); sb = np.bincount(c1, b, minlength=C.SPECIAL + 1)
top = np.argsort(-cnt)[:12]
cum = 0
for k in top:
    ia, ip = divmod(k, C.NB_P); cum += cnt[k]
    print("prev alpha %3d-%3d phi %4d..%4d  frac %.3f (cum %.3f)  bits %.2f" % (ia * 10, ia * 10 + 10, ip * 20 - 180, ip * 20 - 160, cnt[k] / len(b), cum / len(b), sb[k] / cnt[k]))
# helix-like = the most frequent context and its neighbours
hel = top[:2]
mh = np.isin(c1, hel)
print("top-2 contexts: frac %.3f bits %.2f ; rest bits %.2f" % (mh.mean(), b[mh].mean(), b[~mh].mean()))
