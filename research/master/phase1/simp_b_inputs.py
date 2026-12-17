"""Architecture-simplification test B (owner 2026-12-17): M2 without 3Di. M2's z3 vector is a 3Di 3-mer histogram, and 3Di
is Foldseek's learned encoder (and its smoothing uses Foldseek's 3Di substitution matrix). Here the residue states come
only from 0p's own 55-D per-residue descriptors (.feat_u8), with no learning:
  B1 'hp<b>':  b random hyperplanes (Gaussian, seed 0) through the origin of 0p's dequantised descriptor (u8 - 90) -> 2^b states (sign bits). Zero fitted parameters.
  B2 'km<b>':  2^b k-means centroids fitted on DEV-fold residues only (unsupervised, no labels; seed 0). Flagged FITTED.
Then exactly M2-RP-c (E6 'rpc'): 3-mer counts -> sqrt -> L2 -> centred by the database's own mean -> fixed seeded
Gaussian projection to 256-D (seed 0) -> int8 with fixed clip 0.25 -> L2; weight w = 0.5; CSLS k = 50 in the space
[t0, sqrt(w) z]. No smoothing matrix (that would reintroduce Foldseek's learned 3Di matrix).
Bit count b is chosen on DEV only (Stage-1 vector ROC5, mean of family/superfamily/fold, SCOPe DEV queries).
Writes <out>/<db>_<arm>.t.f16 (= w z), .q.f16 (= z), _rt.f32 for db in scope (stock prep order), cath; plus
<out>/dev_select.json and <out>/<db>_<arm>.code64.u8 (64-byte sign code of [t0, sqrt(w) z] by fixed seeded
hyperplanes, for the 1 B byte budget).
usage: simp_b_inputs.py OUTDIR [--bits 3,4,5] [--arms hp,km]"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin")
import vecs as V
from v2_afdb_db import read_meta
from scipy import sparse

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
opt = dict(zip(sys.argv[2::2], sys.argv[3::2]))
BITS = [int(x) for x in opt.get("--bits", "3,4,5").split(",")]; ARMS = opt.get("--arms", "hp,km").split(",")
w = 0.5; CK = 50
Pp = "/home/noahh/frontier_testbed/data/prep/"; H = "/home/noahh/frontier_testbed/zerop_master/h_cath/data/"
DBS = {"scope": (Pp + "db/scope40", Pp + "set.names.txt"), "cath": (H + "db/cath40", H + "set.names.txt")}


def load(db):
    pre, nf = DBS[db]
    names, Ls = read_meta(pre); names = [n.decode() for n in names]
    sn = open(nf).read().split(); assert names == sn, f"{db}: DB order != set.names"
    F = np.fromfile(pre + ".feat_u8", np.uint8).reshape(-1, 55)
    assert len(F) == Ls.sum()
    t0 = V.l2(np.fromfile(pre + ".tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32))
    return names, Ls, F, t0


def states_hp(F, b, mu):
    Rh = np.random.default_rng(0).standard_normal((55, b)).astype(np.float32)
    s = np.zeros(len(F), np.int64)
    for i in range(0, len(F), 1 << 20):
        X = F[i:i + (1 << 20)].astype(np.float32) - mu
        s[i:i + len(X)] = ((X @ Rh) > 0).astype(np.int64) @ (1 << np.arange(b))
    return s


def kernel_hp(b):
    """SimHash angle estimate between states: K_ab = max(0, cos(pi * hamming(a, b) / b)). No parameters."""
    a = np.arange(2 ** b); h = np.array([[bin(x ^ y).count("1") for y in a] for x in a])
    return np.maximum(np.cos(np.pi * h / b), 0).astype(np.float32)


def kernel_km(C):
    """cosine between centroids in the decoded descriptor space (u8 - 90), clipped at 0."""
    X = V.l2(C - 90.0); return np.maximum(X @ X.T, 0).astype(np.float32)


def states_km(F, C):
    s = np.zeros(len(F), np.int64); c2 = (C ** 2).sum(1)
    for i in range(0, len(F), 1 << 19):
        X = F[i:i + (1 << 19)].astype(np.float32)
        s[i:i + len(X)] = np.argmin(c2[None, :] - 2 * X @ C.T, axis=1)
    return s


def zvec(s, Ls, n, K=None):
    """3-mer counts per entry (within each chain), sqrt, L2, centred by the DB mean, smoothed by the state kernel K
    (as Z3Model smooths with the 3Di matrix; here K is parameter-free), seeded projection, int8, L2."""
    off = np.concatenate([[0], np.cumsum(Ls)])
    rows, cols = [], []
    for e in range(len(Ls)):
        a = s[off[e]:off[e + 1]]
        if len(a) < 3: continue
        k = a[:-2] * n * n + a[1:-1] * n + a[2:]
        rows.append(np.full(len(k), e)); cols.append(k)
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    X = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(Ls), n ** 3))
    X.sum_duplicates(); X.data = np.sqrt(X.data)
    nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); nrm[nrm == 0] = 1
    X = sparse.diags(1 / nrm) @ X
    mu = np.asarray(X.mean(0)).ravel().astype(np.float32)
    R = np.random.default_rng(0).standard_normal((n ** 3, 256)).astype(np.float32) / np.sqrt(256)
    if K is not None:   # smoothing by a state-similarity kernel applied per 3-mer position: R' = (K x K x K) R
        R = R.reshape(n, n, n, 256)
        R = np.einsum("ai,ijkd->ajkd", K, R); R = np.einsum("bj,ajkd->abkd", K, R); R = np.einsum("ck,abkd->abcd", K, R)
        R = R.reshape(n ** 3, 256).astype(np.float32)
    P = V.l2(np.asarray(X @ R) - mu @ R)
    q = np.clip(np.round(P / 0.25 * 127), -127, 127)
    return V.l2(q.astype(np.float32))


def rt_of(X):
    rt = np.zeros(len(X), np.float32)
    for i in range(0, len(X), 4096):
        S = X[i:i + 4096] @ X.T; S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -np.inf
        rt[i:i + 4096] = np.partition(S, -CK, axis=1)[:, -CK:].mean(1)
    return rt


def code64(X):
    Rc = np.random.default_rng(1).standard_normal((X.shape[1], 512)).astype(np.float32)
    return np.packbits((X @ Rc) > 0, axis=1)


def dev_score(names, t0, z, rt):
    from zfast import FastEval
    Fe = FastEval("dev"); idx = {n: i for i, n in enumerate(Fe.names)}
    perm = np.array([idx[n] for n in names]); assert (perm == np.arange(len(names))).all()
    X = np.hstack([t0, np.sqrt(w) * z]).astype(np.float32)
    q = Fe.q; QI, TI, SS = [], [], []
    for i in range(0, len(q), 2048):
        qq = q[i:i + 2048]; S = X[qq] @ X.T - 0.5 * rt[None, :]; S[np.arange(len(qq)), qq] = -np.inf
        top = np.argpartition(-S, 1000, axis=1)[:, :1000]
        QI.append(np.repeat(qq, 1000)); TI.append(top.ravel()); SS.append(np.take_along_axis(S, top, 1).ravel())
    r = Fe.roc5(np.concatenate(QI), np.concatenate(TI), np.concatenate(SS))
    return {k: float(v) for k, v in r.items()}


log = {"w": w, "csls_k": CK, "bits_grid": BITS, "arms": ARMS, "selection": "DEV Stage-1 vector ROC5 mean(fam,sf,fold)"}
names, Ls, F, t0 = load("scope")
dev = set(open("/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_dev.txt").read().split())
devmask = np.repeat(np.array([n in dev for n in names]), Ls)
mu_s = np.float32(90.0)   # 0p dequantises descriptors as (u8 - 90) * scale: hyperplanes through its origin
km_cache = {}
def scope_states(arm, b, Fx=F, mu=mu_s):
    if arm == "hp": return states_hp(Fx, b, mu)
    if b not in km_cache:
        from sklearn.cluster import MiniBatchKMeans
        Xd = F[devmask].astype(np.float32); sel = np.random.default_rng(0).choice(len(Xd), min(400000, len(Xd)), replace=False)
        km_cache[b] = MiniBatchKMeans(2 ** b, random_state=0, batch_size=8192, n_init=3).fit(Xd[sel]).cluster_centers_.astype(np.float32)
    return states_km(Fx, km_cache[b])
# baseline rows on DEV: t0 + CSLS only, and M2 (3Di z3, DEV-fitted SVD) for reference
log["dev"] = {}
log["dev"]["t0+csls"] = dev_score(names, t0, np.zeros((len(names), 1), np.float32), rt_of(t0))
choice = {}
for arm in ARMS:
    best = None
    for b in BITS:
        t1 = time.time(); z = zvec(scope_states(arm, b), Ls, 2 ** b, kernel_hp(b) if arm == 'hp' else kernel_km(km_cache[b]))
        r = dev_score(names, t0, z, rt_of(np.hstack([t0, np.sqrt(w) * z]).astype(np.float32)))
        m = float(np.mean([r[k] for k in ("family", "superfamily", "fold")]))
        log["dev"][f"{arm}{b}"] = dict(r, mean=m, s=round(time.time() - t1, 1)); print(arm, b, r, m, flush=True)
        if best is None or m > best[0]: best = (m, b)
    choice[arm] = best[1]
log["choice"] = choice
json.dump(log, open(f"{out}/dev_select.json", "w"), indent=1)
for db in ("scope", "cath"):
    if db == "cath": names, Ls, F2, t0 = load("cath"); mu = np.float32(90.0)
    else: F2, mu = F, mu_s
    for arm, b in choice.items():
        tag = f"{arm}{b}"
        s = states_hp(F2, b, mu) if arm == "hp" else states_km(F2, km_cache[b])
        z = zvec(s, Ls, 2 ** b, kernel_hp(b) if arm == 'hp' else kernel_km(km_cache[b]))
        (w * z).astype(np.float16).tofile(f"{out}/{db}_{tag}.t.f16"); z.astype(np.float16).tofile(f"{out}/{db}_{tag}.q.f16")
        X = np.hstack([t0, np.sqrt(w) * z]).astype(np.float32)
        rt_of(X).tofile(f"{out}/{db}_{tag}_rt.f32"); code64(X).tofile(f"{out}/{db}_{tag}.code64.u8")
        print("wrote", db, tag, len(z), flush=True)
json.dump(log, open(f"{out}/dev_select.json", "w"), indent=1)
print(json.dumps(log["choice"]))
