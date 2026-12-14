"""Step 2: compression sweep (asymmetric float query vs coded entries). Writes cache/codec_<name>.npy
(top-5000 index lists per subset query) and results_s2.json (recall numbers)."""
import json, sys
import numpy as np
from common import *

import vq as C

T = tier0(); qi = qidx(); Q = T[qi]
N = len(T)
rng = np.random.default_rng(0)
half = rng.permutation(N)[: N // 2]           # unsupervised fits use a random half of the domains
FIT = sys.argv[1] if len(sys.argv) > 1 else "half"
Xt = T[half] if FIT == "half" else T
gt = stock_top(1000); rel = rel_all_list()
res_path = EXP / f"results_s2_{FIT}.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}


def report(name, bpe, Qp, Tp):
    sc = Qp @ Tp.T
    top = topn_from_scores(sc, qi, 5000)
    np.save(CACHE / f"codec_{FIT}_{name}.npy", top[:, :5000].astype(np.int32))
    r = {"bytes": bpe, "Bres174": bpe / 174, "Bres268": bpe / 268}
    for n in (1000, 2000, 5000):
        r[f"rec_top1000@{n}"] = recall(top[:, :n], gt)
    for n in (100, 300, 1000):
        r[f"rel@{n}"] = recall(top[:, :n], rel)
    res[name] = r
    print("%-28s %6.1f B  top1000@1000/2000/5000 %.3f %.3f %.3f  rel@100/300/1000 %.3f %.3f %.3f" % (
        name, bpe, r["rec_top1000@1000"], r["rec_top1000@2000"], r["rec_top1000@5000"],
        r["rel@100"], r["rel@300"], r["rel@1000"]), flush=True)
    res_path.write_text(json.dumps(res, indent=1))


which = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ref", "sq", "trunc", "itq", "pq", "opq", "rq"]

if "ref" in which:
    report("fp32", 2048, Q, T)
    report("fp16", 1024, Q, tier0_fp16())

if "sq" in which:
    for b in (8, 4, 2, 1):
        report(f"sq{b}", 512 * b / 8, Q, C.sq_fit(Xt, b, clip=None if b == 8 else {4: 4.0, 2: 2.0, 1: None}[b])(T))

if "trunc" in which:
    mu, Vt, s = C.pca_fit(Xt)
    Rr = C.rand_rot(512, 1)
    for d in (256, 128, 64, 32):
        P = Vt[:d].T
        Qp, Tp = (Q - mu) @ P, (T - mu) @ P
        Tpt = (Xt - mu) @ P
        report(f"pca{d}_f32", d * 4, Qp, Tp)
        for b in (8, 4):
            report(f"pca{d}_sq{b}", d * b / 8, Qp, C.sq_fit(Tpt, b, clip=None if b == 8 else 4.0)(Tp))
        Pr = Rr[:, :d]
        report(f"rr{d}_f32", d * 4, Q @ Pr, T @ Pr)
        report(f"rr{d}_sq8", d, Q @ Pr, C.sq_fit(Xt @ Pr, 8)(T @ Pr))

if "itq" in which:
    for nb in (64, 128, 256, 512):
        mu, W = C.itq_fit(Xt, nb) if nb < 512 else C.itq_fit(Xt, 511)
        B = np.sign((T - mu) @ W); B[B == 0] = 1
        report(f"itq{W.shape[1]}b", W.shape[1] / 8, (Q - mu) @ W, B)
        if nb == 512:
            Rr = C.rand_rot(512, 2); B2 = np.sign(T @ Rr); report("signRR512b", 64, Q @ Rr, B2)
            B3 = np.sign(T - Xt.mean(0)); report("sign512b_raw", 64, Q, B3)

if "pq" in which:
    for M in (8, 16, 32, 64, 128):
        Cs = C.pq_fit(Xt, M)
        report(f"pq{M}x8", M, Q, C.pq_decode(C.pq_encode(T, Cs), Cs))
    for M in (32, 64, 128):   # 4-bit "fast-scan" PQ
        Cs = C.pq_fit(Xt, M, K=16)
        report(f"pq{M}x4", M / 2, Q, C.pq_decode(C.pq_encode(T, Cs), Cs))

if "opq" in which:
    for M in (8, 16, 32, 64, 128):
        R, Cs = C.opq_fit(Xt, M, outer=6 if M <= 32 else 4)
        report(f"opq{M}x8", M, Q @ R, C.pq_decode(C.pq_encode(T @ R, Cs), Cs))
    for M in (32, 64):
        R, Cs = C.opq_fit(Xt, M, K=16, outer=6)
        report(f"opq{M}x4", M / 2, Q @ R, C.pq_decode(C.pq_encode(T @ R, Cs), Cs))

if "rq" in which:
    Cs = C.rq_fit(Xt, 32)
    R_ = T.copy(); Y = np.zeros_like(T)
    for m, Cm in enumerate(Cs):
        a = C.assign(R_, Cm); Y += Cm[a]; R_ -= Cm[a]
        if m + 1 in (8, 16, 32):
            report(f"rq{m + 1}x8", m + 1, Q, Y.copy())
