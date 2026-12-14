"""Evaluation loop for lossy C-alpha storage (exp/coords).

run_point(tag, ca_feat, ca_r3d): recompute 55-D descriptors + 512-D Stage-1 vectors from ca_feat
(reference Python featurizer, 4 worker processes), build a stock DB whose CA array is ca_r3d,
search the 2,000-query subset with and without --rescore3d (4 threads), evaluate, store JSON in
results/<tag>.json. Queries are looked up by name in the same DB, i.e. queries are ALSO lossy
(symmetric setting) unless qdb is given.
"""
import json, os, sys, time, shutil
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"   # 4 worker processes x 1 thread; set before numpy is imported
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parent
BASE = EXP.parent.parent
os.environ["TMPDIR"] = str(BASE / "tmp" / "coords")
sys.path.insert(0, str(BASE / "harness"))
import frontier as H  # noqa: E402

RES = EXP / "results"; RES.mkdir(exist_ok=True)
FEATC = EXP / "featcache"; FEATC.mkdir(exist_ok=True)
_S = None


def S():
    global _S
    if _S is None:
        _S = H.load()
    return _S


def _feat_one(args):
    from zerop.features import featurize
    from zerop.pool import domain_vector
    ca, sg = args
    L = len(ca); bb = np.zeros((L, 3, 3), np.float32); bb[:, 1] = ca
    f = featurize(bb, sg)
    return f, domain_vector(f, sg)


def featurize_all(ca_list, workers=int(os.environ.get("COORDS_WORKERS", "3"))):
    import multiprocessing as mp
    s = S()
    segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(len(ca_list))]
    t = time.time()
    with mp.get_context("fork").Pool(workers) as p:
        out = p.map(_feat_one, zip(ca_list, segs), chunksize=64)
    dt = time.time() - t
    F = np.concatenate([o[0] for o in out]).astype(np.float32)
    T0 = np.stack([o[1] for o in out]).astype(np.float32)
    return F, T0, dt


def rmsd_stats(ca_list):
    s = S(); d2 = np.concatenate([((np.asarray(a, np.float64) - b) ** 2).sum(1) for a, b in zip(ca_list, s.ca)])
    return float(np.sqrt(d2.mean())), float(np.sqrt(d2.max()))


def run_point(tag, ca_feat, ca_r3d=None, rate_bpr=None, extra_info=None, qdb=None, do_r3d0=True, keep_db=False, extra=()):
    out = RES / f"{tag}.json"
    if out.exists():
        return json.loads(out.read_text())
    s = S(); ca_r3d = ca_feat if ca_r3d is None else ca_r3d
    F, T0, tfeat = featurize_all(ca_feat)
    dbdir = EXP / "db" / tag; dbdir.mkdir(parents=True, exist_ok=True)
    db = H.make_db(dbdir / "db", feat=F, tier0=T0, ca=[np.asarray(c, np.float32) for c in ca_r3d])
    r = {"tag": tag, "rate_bpr": rate_bpr, "feat_sec": tfeat, "feat_res_per_s_4proc": float(s.off[-1] / tfeat)}
    r["rmsd_feat"], r["maxdev_feat"] = rmsd_stats(ca_feat)
    r["rmsd_r3d"], r["maxdev_r3d"] = rmsd_stats(ca_r3d)
    for r3 in ((1, 0) if do_r3d0 else (1,)):
        tsv, sec = H.search(db, dbdir / f"r3d{r3}.tsv", queries="sub", qdb=qdb, rescore3d=bool(r3), threads=int(os.environ.get("COORDS_WORKERS", "3")), extra=extra)
        m = H.evaluate_tsv(tsv, "sub")
        r[f"r3d{r3}"] = {"roc5": [m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"]],
                         "sens": [m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]], "sec": sec}
    if extra_info:
        r.update(extra_info)
    if not keep_db:
        shutil.rmtree(dbdir)
    out.write_text(json.dumps(r, indent=1))
    print(fmt(r), flush=True)
    return r


def fmt(r):
    def g(k):
        if k not in r:
            return "      -       "
        a = r[k]["roc5"]; return "%.3f/%.3f/%.3f" % tuple(a)
    rate = ("%.2f" % r["rate_bpr"]) if r.get("rate_bpr") is not None else "-"
    return "%-28s rate=%6s b/res rmsd f/r=%.3f/%.3f  r3d1 %s  r3d0 %s" % (
        r["tag"], rate, r["rmsd_feat"], r["rmsd_r3d"], g("r3d1"), g("r3d0"))
