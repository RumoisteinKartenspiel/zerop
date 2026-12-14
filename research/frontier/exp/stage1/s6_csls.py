"""OPQ / RQ at 16, 32, 64 B/entry, plain cosine and CSLS (score = q.t_hat - 0.5 r_t, r_t = mean
q-free cosine of t_hat to its 200 nearest DB entries, computed among the DECODED vectors; at scale this is a
build-time per-entry scalar, +2 B/entry as fp16). e2e at K=1000 from the all-pairs table."""
import json
import numpy as np
from common import *
import vq as C
from allpairs import e2e_table

T = tier0(); qi = qidx(); Q = T[qi]; N = len(T)
half = np.random.default_rng(0).permutation(N)[: N // 2]; Xt = T[half]
rel = rel_all_list(); res = {}


def rt(X, k=200):
    r = np.empty(len(X), np.float32)
    for b in range(0, len(X), 2000):
        S_ = X[b:b + 2000] @ X.T; S_[np.arange(len(S_)), np.arange(b, b + len(S_))] = -np.inf
        r[b:b + 2000] = np.sort(np.partition(-S_, k, 1)[:, :k], 1).mean(1) * -1
    return r


def run(name, bpe, Qp, Tp):
    sc = Qp @ Tp.T
    for tag, s in (("cos", sc), ("csls", sc - 0.5 * rt(Tp)[None])):
        top = topn_from_scores(s, qi, 1000); m = e2e_table(top)
        r = {"bytes": bpe + (2 if tag == "csls" else 0), "rel@1000": recall(top, rel),
             "roc5": [m[l]["roc5"] for l in ("family", "superfamily", "fold")],
             "sens": [m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]]}
        res[f"{name}_{tag}"] = r
        print("%-16s %-4s %5.0f B  rel@1000 %.3f  ROC5 %.3f/%.3f/%.3f  sens %.3f/%.3f/%.3f" % (
            name, tag, r["bytes"], r["rel@1000"], *r["roc5"], *r["sens"]), flush=True)
        (EXP / "results_s6_csls.json").write_text(json.dumps(res, indent=1))


run("fp16", 1024, Q, tier0_fp16())
for M in (16, 32, 64):
    R, Cs = C.opq_fit(Xt, M, outer=6 if M <= 32 else 4)
    run(f"opq{M}x8", M, Q @ R, C.pq_decode(C.pq_encode(T @ R, Cs), Cs))
Cs = C.rq_fit(Xt, 64)
R_ = T.copy(); Y = np.zeros_like(T)
for m, Cm in enumerate(Cs):
    a = C.assign(R_, Cm); Y += Cm[a]; R_ -= Cm[a]
    if m + 1 in (16, 32, 64):
        run(f"rq{m + 1}x8", m + 1, Q, Y.copy())
