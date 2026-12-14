"""Search-accuracy check for sphc-decoded coordinates (same code path as exp/coords/evallib.run_point).

usage: eval_search.py TAG DEC_PREFIX_HALF0 DEC_PREFIX_HALF1
  DEC_PREFIX_HALFh: output prefix of `sphc decode` for the file holding the entries with index % 2 == h
  (coded with the model trained on the other half). Decoded coordinates are in the canonical frame; they are
  moved back to the original frame with the rigid motion of the original (descriptors, lDDT and TM are
  invariant, this only makes RMSDs comparable). Then: descriptors + Stage-1 vectors recomputed with the
  reference featurizer (4 processes x 1 BLAS thread), stock DB via harness.make_db, 2,000-query subset
  searched with and without --rescore3d (4 threads), evaluated with the harness.
"""
import os, sys, json, time, shutil
BASE = "$TESTBED"
os.environ["TMPDIR"] = BASE + "/tmp/codec"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path
import numpy as np
sys.path.insert(0, BASE + "/harness")
import frontier as H  # noqa: E402

HERE = Path(__file__).resolve().parent


def canon(ca):
    X = np.asarray(ca, np.float64); t = X[0].copy(); X = X - t
    e1 = X[1] / np.linalg.norm(X[1]); v = X[2] - e1 * (X[2] @ e1)
    if np.linalg.norm(v) < 1e-6:
        v = np.cross(e1, [0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.cross(e1, [1.0, 0, 0])
    e2 = v / np.linalg.norm(v); e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3]), t


def _feat_one(args):
    from zerop.features import featurize
    from zerop.pool import domain_vector
    ca, sg = args
    L = len(ca); bb = np.zeros((L, 3, 3), np.float32); bb[:, 1] = ca
    f = featurize(bb, sg)
    return f, domain_vector(f, sg)


def main():
    tag, p0, p1 = sys.argv[1:4]
    s = H.load(); N = len(s.names)
    D = [None] * N
    for h, p in ((0, p0), (1, p1)):
        L = np.fromfile(p + ".len.i32", np.int32); ca = np.fromfile(p + ".ca.f32", np.float32).reshape(-1, 3)
        sg = np.fromfile(p + ".seg.i32", np.int32)
        idx = np.arange(h, N, 2); assert len(idx) == len(L)
        o = 0
        for j, i in enumerate(idx):
            assert L[j] == s.L[i]
            seg_o = s.seg[s.off[i]:s.off[i + 1]]; seg_d = sg[o:o + L[j]]
            assert np.array_equal(seg_o[1:] != seg_o[:-1], seg_d[1:] != seg_d[:-1]), ("segment breaks differ", i)
            R, t = canon(s.ca[i])
            D[i] = (ca[o:o + L[j]].astype(np.float64) @ R + t).astype(np.float32)
            o += L[j]
    d2 = np.concatenate([((D[i].astype(np.float64) - s.ca[i]) ** 2).sum(1) for i in range(N)])
    r = {"tag": tag, "rmsd": float(np.sqrt(d2.mean())), "p99": float(np.sqrt(np.percentile(d2, 99))), "max": float(np.sqrt(d2.max()))}
    print(r, flush=True)
    import multiprocessing as mp
    segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(N)]
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        out = pool.map(_feat_one, zip(D, segs), chunksize=64)
    r["feat_sec"] = time.time() - t0
    F = np.concatenate([o[0] for o in out]).astype(np.float32); T0 = np.stack([o[1] for o in out]).astype(np.float32)
    dbdir = HERE / "db" / tag; dbdir.mkdir(parents=True, exist_ok=True)
    db = H.make_db(dbdir / "db", feat=F, tier0=T0, ca=D)
    for r3 in (1, 0):
        tsv, sec = H.search(db, dbdir / f"r3d{r3}.tsv", queries="sub", rescore3d=bool(r3), threads=4)
        m = H.evaluate_tsv(tsv, "sub")
        r[f"r3d{r3}"] = {"roc5": [m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"]],
                         "sens": [m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]], "sec": sec}
        print(f"r3d{r3}", H.short(m), "%.1f s" % sec, flush=True)
    shutil.rmtree(dbdir)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"search_{tag}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
