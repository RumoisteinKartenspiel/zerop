"""0p alphabet: quantizers, direct DB writer, evaluation driver (exp/alphabet).

DB writing: the stock 0PDBv4 stores per residue int8 (u8-90) * rscale (fp32). We write .feat_u8 and
.rscale_f32 directly from arbitrary reconstruction vectors (norm preserved through rscale), and symlink
the unchanged stock files (meta, aa, ca, tier0_fp16). With unit reconstructions this is byte-identical
to harness.make_db(feat=...) (verified: same quantizer as createdb, Q_INT8_MAX=90).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

BASE = Path("$TESTBED")
EXP = BASE / "exp" / "alphabet"
sys.path.insert(0, str(BASE / "harness"))
import frontier as H  # noqa: E402

QMAX = 90
_S = None


def S():
    global _S
    if _S is None:
        _S = H.load()
        F = np.asarray(_S.feat, np.float32)
        n = np.linalg.norm(F, axis=1)
        _S.valid = n > 0
        _S.X = (F / np.maximum(n, 1e-8)[:, None]).astype(np.float32)
        _S.dom = np.repeat(np.arange(len(_S.names)), _S.L)
        _S.aa = np.frombuffer("".join(_S.seq).encode(), np.uint8)
        _S.sf = np.array([".".join(_S.lab[n].split(".")[:3]) for n in _S.names])
    return _S


# ---------------------------------------------------------------- quantizers
def _argmax_dot(X, C, chunk=65536):
    out = np.empty(len(X), np.int32); best = np.empty(len(X), np.float32)
    for i in range(0, len(X), chunk):
        d = X[i:i + chunk] @ C.T
        out[i:i + chunk] = d.argmax(1); best[i:i + chunk] = d[np.arange(len(d)), out[i:i + chunk]]
    return out, best


def _argmin_l2(X, C, chunk=65536):
    cn = (C * C).sum(1)
    out = np.empty(len(X), np.int32)
    for i in range(0, len(X), chunk):
        d = cn[None, :] - 2 * (X[i:i + chunk] @ C.T)
        out[i:i + chunk] = d.argmin(1)
    return out


def spherical_kmeans(X, K, iters=25, seed=0, verbose=False):
    """Unit centroids maximizing sum of cosine. X unit rows. Init: random data rows (k-means|| is overkill)."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for it in range(iters):
        a, b = _argmax_dot(X, C)
        M = np.zeros_like(C); _scatter_add(M, a, X)
        cnt = np.bincount(a, minlength=K)
        dead = np.where(cnt == 0)[0]
        n = np.linalg.norm(M, axis=1)
        C = M / np.maximum(n, 1e-12)[:, None]
        if len(dead):   # re-seed dead centroids with worst-fit points
            worst = np.argsort(b)[:len(dead)]; C[dead] = X[worst]
        if verbose:
            print(f"  it {it} mean cos {b.mean():.4f} dead {len(dead)}", flush=True)
    return C.astype(np.float32)


def _scatter_add(M, a, X):
    # sort-based segmented sum (fast for large K)
    o = np.argsort(a, kind="stable"); a_s = a[o]
    starts = np.r_[0, np.where(np.diff(a_s))[0] + 1]
    sums = np.add.reduceat(X[o], starts, axis=0)
    M[a_s[starts]] += sums


def kmeans_l2(X, K, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for it in range(iters):
        a = _argmin_l2(X, C)
        M = np.zeros_like(C); _scatter_add(M, a, X)
        cnt = np.bincount(a, minlength=K)
        nz = cnt > 0
        C[nz] = M[nz] / cnt[nz, None]
        if (~nz).any():
            C[~nz] = X[rng.choice(len(X), (~nz).sum(), replace=False)]
    return C.astype(np.float32)


def cell_means(X, codes, K):
    """Conditional mean E[x | code] (not renormalized): the MSE/expected-dot optimal reconstruction."""
    M = np.zeros((K, X.shape[1]), np.float64); _scatter_add(M, codes, X.astype(np.float64))
    cnt = np.bincount(codes, minlength=K)
    return (M / np.maximum(cnt, 1)[:, None]).astype(np.float32), cnt


# ---------------------------------------------------------------- DB writer
STOCK = str(H.STOCK_DB)


def write_db(prefix, V, tier0=None):
    """V: (Nres, 55) reconstruction vectors in set order (zero rows allowed). tier0: optional (N,512) fp32."""
    prefix = str(prefix); Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    V = np.asarray(V, np.float32)
    m = np.abs(V).max(1)
    rs = np.where(m > 1e-12, m / QMAX, 0).astype(np.float32)
    inv = np.where(m > 1e-12, QMAX / np.maximum(m, 1e-12), 0).astype(np.float32)
    u8 = (np.clip(np.rint(V * inv[:, None]), -QMAX, QMAX) + QMAX).astype(np.uint8)
    u8.tofile(prefix + ".feat_u8"); rs.tofile(prefix + ".rscale_f32")
    for e in (".meta", ".aa", ".ca") + (() if tier0 is not None else (".tier0_fp16",)):
        p = Path(prefix + e)
        if p.exists() or p.is_symlink():
            p.unlink()
        os.symlink(STOCK + e, p)
    if tier0 is not None:
        T = np.asarray(tier0, np.float32); n = np.linalg.norm(T, axis=1, keepdims=True)
        (T / np.maximum(n, 1e-12)).astype(np.float16).tofile(prefix + ".tier0_fp16")
    return prefix


def drop_db(prefix):
    for e in (".feat_u8", ".rscale_f32", ".meta", ".aa", ".ca", ".tier0_fp16"):
        p = Path(str(prefix) + e)
        if p.exists() or p.is_symlink():
            p.unlink()


# ---------------------------------------------------------------- evaluation
RES = EXP / "results"


def evaluate(name, V, tier0=None, modes=("asym_r0", "sym_r0", "asym_r1", "sym_r1"), meta=None, qsets=None, keep_tsv=False, lut=None):
    """Write DB from V, run the requested modes, evaluate on 'sub' (+ optional named query subsets).
    Results appended to results/<name>.json."""
    RES.mkdir(exist_ok=True)
    out_p = RES / f"{name}.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {"name": name}
    if meta:
        res.update(meta)
    db = write_db(EXP / "db" / name, V, tier0)
    try:
        for md in modes:
            if md in res and not (qsets and any(f"{md}:{k}" not in res for k in qsets)):
                continue
            tsv = EXP / "hits" / f"{name}.{md}.tsv"
            asym = md.startswith("asym") or md.startswith("lut"); r3 = md.endswith("r1")
            if md.startswith("lut"):
                tj = str(tsv) + ".timing.json"
                _, sec = search_lut(db, lut[0], lut[1], tsv, qdb=H.Q_SUB_DB, rescore3d=r3, extra=["--timing-json", tj])
                res[md + "_timing"] = json.loads(Path(tj).read_text()); Path(tj).unlink()
            elif md.startswith("stock"):    # stock engine with timing (for speed comparison)
                tj = str(tsv) + ".timing.json"
                _, sec = H.search(db, tsv, qdb=H.Q_SUB_DB, rescore3d=r3, threads=4, extra=["--timing-json", tj])
                res[md + "_timing"] = json.loads(Path(tj).read_text()); Path(tj).unlink()
            else:
                _, sec = H.search(db, tsv, qdb=H.Q_SUB_DB if asym else None, rescore3d=r3, threads=int(os.environ.get("ALPHA_THREADS", "4")))
            hits = H.read_zerop_hits(str(tsv))
            m = H.evaluate_hits(hits, "sub"); m["sec"] = sec
            res[md] = m
            for k, qs in (qsets or {}).items():
                mm = H.evaluate_subset(hits, S().lab, S().names, set(qs))
                res[f"{md}:{k}"] = mm
            print(f"{name:28s} {md:8s} {H.short(m)}  {sec:.0f}s", flush=True)
            if not keep_tsv:
                tsv.unlink()
            out_p.write_text(json.dumps(res, indent=1))
    finally:
        drop_db(db)
    return res


# ---------------------------------------------------------------- LUT engine (asymmetric, codes in DB)
LUT_BIN = EXP / "cpp" / "sw_lut"


def write_lut(prefix, tables, codes):
    """tables: list of (K_j, 55) float arrays (additive stages); codes: (Nres, nst) ints in [0, K_j)."""
    prefix = str(prefix)
    with open(prefix + ".lutcb", "wb") as f:
        np.array([len(tables)] + [len(t) for t in tables], np.int32).tofile(f)
        np.concatenate(tables).astype(np.float32).tofile(f)
    np.ascontiguousarray(codes, np.uint16).tofile(prefix + ".lutcodes")
    return prefix + ".lutcb", prefix + ".lutcodes"


def search_lut(tdb, cbf, codesf, out_tsv, qdb=None, rescore3d=False, threads=4, extra=()):
    import subprocess
    out_tsv = str(out_tsv); Path(out_tsv).parent.mkdir(parents=True, exist_ok=True)
    qarg = str(qdb) if qdb is not None else str(H.PREP / "queries_sub.txt")
    cmd = ["nice", "-n", "19", str(LUT_BIN), "search", qarg, str(tdb), out_tsv, "--topk", str(H.TOPK),
           "--max-out", str(H.TOPK), "--threads", str(threads)] + H.FLAGS + (["--rescore3d"] if rescore3d else []) + list(map(str, extra))
    env = dict(os.environ, ZEROP_LUT_CB=str(cbf), ZEROP_LUT_CODES=str(codesf))
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr[-2000:])
    return out_tsv, time.time() - t
