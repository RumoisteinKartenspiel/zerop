"""Step 3: two-step Stage 1. A small first code scans everything and keeps a pool of P; the pool is
re-ranked with a larger code (or the exact fp16 vector) and the top-K go to Stage 2.
Reports recall + exact end-to-end accuracy from the all-pairs table."""
import json, sys
import numpy as np
from common import *
import vq as C
from allpairs import e2e_table

T = tier0(); qi = qidx(); Q = T[qi]; N = len(T)
half = np.random.default_rng(0).permutation(N)[: N // 2]; Xt = T[half]
gt = stock_top(1000); rel = rel_all_list(); T16 = tier0_fp16()
res = {}

# first-stage codes (fit on half the domains)
first = {}
for nb in (64, 128):
    mu_, W_ = C.itq_fit(Xt, nb); B_ = np.sign((T - mu_) @ W_); first[f"itq{nb}b"] = (nb // 8, (Q - mu_) @ W_, B_)
R, Cs = C.opq_fit(Xt, 32, K=16, outer=6); first["opq32x4"] = (16, Q @ R, C.pq_decode(C.pq_encode(T @ R, Cs), Cs))
# second-stage rerankers
mu5, W5 = C.itq_fit(Xt, 511); B5 = np.sign((T - mu5) @ W5)
second = {"itq511b": (64, (Q - mu5) @ W5, B5), "sq4": (256, Q, C.sq_fit(Xt, 4, clip=4.0)(T)), "fp16": (1024, Q, T16)}

for fn, (fb, fq, fx) in first.items():
    s1 = fq @ fx.T; s1[np.arange(len(qi)), qi] = -np.inf
    order = np.argsort(-s1, 1)
    for sn, (sb, sq_, sx) in second.items():
        for P in (1000, 2000, 3000, 5000):
            pool = order[:, :P]
            s2 = np.einsum("qd,qpd->qp", sq_, sx[pool]) if False else np.stack([sq_[i] @ sx[pool[i]].T for i in range(len(qi))])
            o = np.argsort(-s2, 1)[:, :1000]; cand = np.take_along_axis(pool, o, 1)
            m = e2e_table(cand)
            key = f"{fn}->{sn}@P{P}"
            res[key] = {"bytes_first": fb, "bytes_second": sb, "P": P, "rec_top1000": recall(cand, gt),
                        "rel": recall(cand, rel), "roc5": [m[l]["roc5"] for l in ("family", "superfamily", "fold")],
                        "sens": [m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]]}
            print("%-34s rec_top1000 %.3f rel %.3f  %s" % (key, res[key]["rec_top1000"], res[key]["rel"], H.short(m)), flush=True)
            (EXP / "results_s3.json").write_text(json.dumps(res, indent=1))
