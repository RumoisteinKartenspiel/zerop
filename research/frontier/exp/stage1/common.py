"""Shared helpers for the stage1 experiments (ground truth, recall, engine runs)."""
import os, sys, json, time
from pathlib import Path
import numpy as np

BASE = Path("$TESTBED")
EXP = BASE / "exp" / "stage1"
os.environ["TMPDIR"] = str(BASE / "tmp" / "stage1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")
sys.path.insert(0, str(BASE / "harness"))
import frontier as H  # noqa: E402

CACHE = EXP / "cache"; CACHE.mkdir(exist_ok=True)

_S = None
def S():
    global _S
    if _S is None:
        _S = H.load()
    return _S


def names():
    return S().names


def qidx():
    nm = names(); pos = {n: i for i, n in enumerate(nm)}
    return np.array([pos[q] for q in H.query_names("sub")])


def tier0():
    return np.asarray(S().tier0, np.float32)


def tier0_fp16():
    """What the engine actually uses: fp16-rounded vectors."""
    return tier0().astype(np.float16).astype(np.float32)


def labels():
    nm = names(); lab = S().lab
    fam = np.array([lab[n] for n in nm])
    sf = np.array([".".join(l.split(".")[:3]) for l in fam])
    fold = np.array([".".join(l.split(".")[:2]) for l in fam])
    return fam, sf, fold


def topn_from_scores(sc, qi, n):
    """sc: (Q, N) scores; exclude self; return (Q, n) indices sorted desc (ties by index)."""
    sc = sc.copy()
    sc[np.arange(len(qi)), qi] = -np.inf
    part = np.argpartition(-sc, n, axis=1)[:, :n]
    ps = np.take_along_axis(sc, part, 1)
    o = np.lexsort((part, -ps), axis=1)
    return np.take_along_axis(part, o, 1)


def score_asym(Q, T, bs=4096):
    return Q @ T.T


def stock_top(n=1000):
    f = CACHE / f"stock_top{n}.npy"
    if f.exists():
        return np.load(f)
    T = tier0_fp16(); qi = qidx()
    top = topn_from_scores(T[qi] @ T.T, qi, n)
    np.save(f, top); return top


def recall(cand, gt):
    """mean over queries of |cand_q ∩ gt_q| / |gt_q|; cand/gt: lists or 2D arrays."""
    r = []
    for c, g in zip(cand, gt):
        g = set(np.asarray(g).tolist())
        if not g:
            continue
        r.append(len(g & set(np.asarray(c).tolist())) / len(g))
    return float(np.mean(r))


def relevant_final():
    """Ground truth (ii): for each subset query, the targets in the stock final list (sub_r3d1) that
    count as TPs for ROC5 at any level (same fold) and rank above the 5th false positive (other fold)."""
    f = CACHE / "relevant_final.json"
    if f.exists():
        return json.loads(f.read_text())
    nm = names(); pos = {n: i for i, n in enumerate(nm)}
    fam, sf, fold = labels()
    hits = H.read_zerop_hits(str(BASE / "baseline" / "sub_r3d1.tsv"))
    out = {}
    for q in H.query_names("sub"):
        qi = pos[q]; fp = 0; rel = []
        for t, s in sorted(hits.get(q, []), key=lambda x: -x[1]):
            ti = pos[t]
            if fold[ti] != fold[qi]:
                fp += 1
                if fp == 5:
                    break
            else:
                rel.append(ti)
        out[q] = rel
    f.write_text(json.dumps(out)); return out


def rel_list():
    r = relevant_final(); return [r[q] for q in H.query_names("sub")]


def write_cands(path, cand):
    nm = names(); qn = H.query_names("sub")
    with open(path, "w") as f:
        for q, c in zip(qn, cand):
            for t in c:
                if nm[t] != q:
                    f.write(f"{q}\t{nm[t]}\n")
    return path


def e2e(tag, cand, rescore3d=True, keep=False):
    """Run the stock engine on a candidate list; returns metrics dict + seconds."""
    out = EXP / "runs"; out.mkdir(exist_ok=True)
    cf = write_cands(Path(os.environ["TMPDIR"]) / f"{tag}.cands.tsv", cand)
    tsv, sec = H.search(H.STOCK_DB, Path(os.environ["TMPDIR"]) / f"{tag}.hits.tsv", queries="sub",
                        cands_tsv=cf, rescore3d=rescore3d, threads=4)
    m = H.evaluate_tsv(tsv, "sub"); m["sec"] = sec
    os.unlink(cf)
    if not keep:
        os.unlink(tsv)
    (out / f"{tag}.json").write_text(json.dumps(m))
    return m


def short(m):
    return H.short(m) + ("  %.1fs" % m["sec"] if "sec" in m else "")


def rel_all_list():
    """Ground truth (iii): same-fold targets ranked above the 5th other-fold hit in the final ranking with
    NO prefilter (stock Stage 2+3 on all 11,210 targets; from the all-pairs table)."""
    f = CACHE / "relevant_all.json"
    if f.exists():
        return json.loads(f.read_text())
    from allpairs import table
    M = table(); fam, sf, fold = labels(); qi = qidx(); out = []
    for i, q in enumerate(qi):
        o = np.argsort(-M[i]); o = o[np.isfinite(M[i, o])]; fp = 0; rel = []
        for t in o:
            if t == q:
                continue
            if fold[t] != fold[q]:
                fp += 1
                if fp == 5:
                    break
            else:
                rel.append(int(t))
        out.append(rel)
    f.write_text(json.dumps(out)); return out
