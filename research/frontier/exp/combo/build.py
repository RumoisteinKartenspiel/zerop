"""Build DBs for the combo runs and CSLS candidate files from each DB's own Stage-1 vectors.
usage: build.py stock|sph0.3|sph0.45
- stock: uses data/prep/db/scope40 as is; tier0 from set.tier0.bin
- sphX: decoded CA from exp/coords/decoded -> descriptors + 512-D Stage-1 recomputed (exp/coords/evallib path) -> stock DB
Then r_t = mean cos to 200 nearest DB entries (fp16-rounded vectors, self included like exp/accuracy) and
cands_K{1000,2000}.tsv for the 2,000-query subset: top-K by cos(q,t) - 0.5 r_t, self excluded."""
import os, sys, json
os.environ["TMPDIR"] = "$TESTBED/tmp/combo"
os.environ["COORDS_WORKERS"] = "4"
from pathlib import Path
HERE = Path(__file__).resolve().parent; BASE = HERE.parent.parent
sys.path.insert(0, str(BASE / "exp" / "coords")); sys.path.insert(0, str(BASE / "harness"))
import evallib as E   # sets 1 BLAS thread per process
import frontier as H
import numpy as np

which = sys.argv[1]; out = HERE / "db" / which; out.mkdir(parents=True, exist_ok=True)
s = E.S()
if which == "stock":
    T0 = np.asarray(s.tier0, np.float32); db = str(H.STOCK_DB)
else:
    q = which[3:]
    z = np.load(BASE / f"exp/coords/decoded/c_sph_{q}_0.2_b8_e3.npz", allow_pickle=True)
    D = [np.asarray(c, np.float32) for c in z["D"]]
    rms, mx = E.rmsd_stats(D); print("rmsd", rms, "maxdev", mx, flush=True)
    F, T0, dt = E.featurize_all(D, workers=4); print("featurize sec", dt, flush=True)
    db = H.make_db(out / "db", feat=F, tier0=T0, ca=D)
    del F
(out / "dbpath.txt").write_text(db)
T = T0.astype(np.float16).astype(np.float32)
nr = np.linalg.norm(T, axis=1, keepdims=True); print("zero-norm entries", int((nr == 0).sum())); T = np.where(nr > 0, T / np.maximum(nr, 1e-12), 0)  # tier0 is already ~unit; guard zeros
N = len(T); r = np.zeros(N, np.float32)
for b in range(0, N, 1000):
    S_ = T[b:b + 1000] @ T.T; r[b:b + 1000] = np.sort(S_, 1)[:, -200:].mean(1)
np.save(out / "rt_k200.npy", r)
idx = {n: i for i, n in enumerate(s.names)}
qs = np.array([idx[n] for n in H.query_names("sub")])
for K in (1000, 2000):
    with open(out / f"cands_K{K}.tsv", "w") as f:
        for b in range(0, len(qs), 500):
            qb = qs[b:b + 500]; Sq = T[qb] @ T.T - 0.5 * r[None, :]; Sq[np.arange(len(qb)), qb] = -np.inf
            top = np.argsort(-Sq, 1)[:, :K]
            for i, qi in enumerate(qb):
                f.write("".join(f"{s.names[qi]}\t{s.names[tj]}\n" for tj in top[i]))
print("done", which, db, flush=True)
