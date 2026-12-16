"""E6 (review 2026-12-16): the 3Di vector z3 without any fitted basis. Same smoothed, square-rooted, L2-normalised 3Di
3-mer histogram (8,000-D, Foldseek's 3Di substitution matrix, tau 3) as vecs.Z3Model.raw, projected to 256-D by a fixed
seeded Gaussian matrix (seed 0) instead of the DEV-fitted SVD; int8 with a fixed clip 0.25 (4 sigma of a unit vector's
coordinate in 256-D) instead of the fitted 99.9 % percentile. Variants: rp = no centring; rpc = centred by the mean of
the target database itself (computed at build time from the database, like the CSLS term; no reference set).
Writes for SCOPe40 (stock DB order) and CATH S40: <db>_<var>.t.f16 (= w * z3), <db>_<var>.q.f16 (= z3), and the CSLS
term <db>_<var>_rt.f32 (k = 50 in the space t0 + w z3), w = 0.5.   usage: e6_rp_inputs.py OUTDIR"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
out = sys.argv[1]; os.makedirs(out, exist_ok=True); w = 0.5
zm = V.Z3Model(); R = np.random.default_rng(0).standard_normal((8000, 256)).astype(np.float32) / np.sqrt(256)
def proj(raw, mu):
    P = V.l2((raw - mu) @ R); q = np.clip(np.round(P / 0.25 * 127), -127, 127)
    return V.l2(q.astype(np.float32))
def rt_of(X):
    rt = np.zeros(len(X), np.float32)
    for i in range(0, len(X), 4096):
        S = X[i:i + 4096] @ X.T; S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -np.inf
        rt[i:i + 4096] = np.partition(S, -50, axis=1)[:, -50:].mean(1)
    return rt
Pp = "/home/noahh/frontier_testbed/data/prep/"; H = "/home/noahh/frontier_testbed/zerop_master/h_cath/data/"
sn = open(Pp + "set.names.txt").read().split()
dbs = {"scope": (V.l2(np.fromfile(Pp + "db/scope40.tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32)), V.scope_3di(sn))}
cn = open(H + "set.names.txt").read().split(); look = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(H + "fsdb/cath40.lookup")}; ss = V.read_fsdb(H + "fsdb/cath40_ss")
dbs["cath"] = (V.l2(np.fromfile(H + "db/cath40.tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32)), [ss[look[n]] for n in cn])
for db, (t0, seqs) in dbs.items():
    raw = zm.raw(seqs)
    for var, mu in (("rp", 0.0), ("rpc", raw.mean(0))):
        z = proj(raw, mu)
        (w * z).astype(np.float16).tofile(f"{out}/{db}_{var}.t.f16"); z.astype(np.float16).tofile(f"{out}/{db}_{var}.q.f16")
        rt_of(np.hstack([t0, np.sqrt(w) * z]).astype(np.float32)).tofile(f"{out}/{db}_{var}_rt.f32")
        print("wrote", db, var, len(z), flush=True)
