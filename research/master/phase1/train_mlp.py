"""Phase 1 direction (2), step 2: a small non-linear Stage-1 map trained on AFDB-only structure labels.
x = [t0, sqrt(.5) z3] (768) -> u = L2(A (x - mu) + W2 relu(W1 (x - mu) + b1)), 256-D. A starts as the top-256 PCA
basis of AFDB training vectors (unsupervised), W2 = 0 (so training starts from PCA-256). Loss per training query:
-log( sum_{TM >= 0.5} exp(s/tau) / sum_all exp(s/tau) ) over its aligned candidates (Stage-1 top 600 = hard
negatives + 400 random); pairs with 0.3 <= TM < 0.5 are ignored. 10 % of the training queries are held out to pick
the epoch. No SCOPe entry, no TEST fold, no ProteinGym. usage: train_mlp.py TRAIN.npz OUT_MODEL.npz [H] [TAU]"""
import sys, os, json, numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
tr, outp = sys.argv[1], sys.argv[2]; H = int(sys.argv[3]) if len(sys.argv) > 3 else 1024; TAU = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
INIT = sys.argv[5] if len(sys.argv) > 5 else "pca"   # pca: 256-D from PCA; identity: 768-D residual map starting at the summed vector
WD = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
LR = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-3
SEL = sys.argv[8] if len(sys.argv) > 8 else "afdbval"   # afdbval | scopedev (epoch chosen by SCOPe DEV superfamily recall@1000; DEV folds only)
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
z = np.load(tr); t0a = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(-1, 512); z3a = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
vec = lambda r: np.hstack([V.l2(np.asarray(t0a[r], np.float32)), np.sqrt(0.5) * V.l2(z3a[r].astype(np.float32))]).astype(np.float32)
Xq, Xt = vec(z["q_rows"]), vec(z["t_rows"])
mu = Xt.mean(0); Xq -= mu; Xt -= mu
_, _, Vt = np.linalg.svd(Xt[np.random.default_rng(0).choice(len(Xt), 50000, replace=False)], full_matrices=False)
qi, ti, tm = z["qi"], z["ti"], z["tm"]
keep = (tm >= 0.5) | (tm < 0.3); qi, ti, tm = qi[keep], ti[keep], tm[keep]
nq = len(Xq); C = int(np.bincount(qi, minlength=nq).max())
cid = np.zeros((nq, C), np.int64); pos = np.zeros((nq, C), bool); msk = np.zeros((nq, C), bool); fill = np.zeros(nq, np.int64)
for a, b, t in zip(qi, ti, tm):
    k = fill[a]; cid[a, k] = b; pos[a, k] = t >= 0.5; msk[a, k] = True; fill[a] += 1
use = pos.any(1) & (msk.sum(1) > pos.sum(1))
idx = np.where(use)[0]; rng = np.random.default_rng(1); rng.shuffle(idx); nval = len(idx) // 10; val, trn = idx[:nval], idx[nval:]
print(f"queries with positives {use.sum()} / {nq}; C={C}; positives/query {pos[use].sum(1).mean():.1f}", flush=True)
g = lambda a: cp.asarray(a)
DO = 256 if INIT == "pca" else 768
P = {"A": g(Vt[:256].astype(np.float32) if INIT == "pca" else np.eye(768, dtype=np.float32)), "W1": g((np.random.default_rng(2).normal(size=(H, 768)) / np.sqrt(768)).astype(np.float32)),
     "b1": cp.zeros(H, cp.float32), "W2": cp.zeros((DO, H), cp.float32)}
Mo = {k: cp.zeros_like(v) for k, v in P.items()}; Ve = {k: cp.zeros_like(v) for k, v in P.items()}
Xqg, Xtg = g(Xq), g(Xt); cidg, posg, mskg = g(cid), g(pos), g(msk)
def fwd(X):
    z1 = X @ P["W1"].T + P["b1"]; a1 = cp.maximum(z1, 0); h = X @ P["A"].T + a1 @ P["W2"].T
    n = cp.linalg.norm(h, axis=1, keepdims=True) + 1e-9; return h / n, (X, z1, a1, h, n)
def bwd(du, cache, G):
    X, z1, a1, h, n = cache; u = h / n
    dh = (du - u * (u * du).sum(1, keepdims=True)) / n
    G["W2"] += dh.T @ a1; G["A"] += dh.T @ X; dz = (dh @ P["W2"]) * (z1 > 0); G["W1"] += dz.T @ X; G["b1"] += dz.sum(0)
def loss_batch(b, train=True):
    b = g(b); B = len(b); uq, cq = fwd(Xqg[b]); ct = cidg[b]; ut, cT = fwd(Xtg[ct.ravel()]); ut3 = ut.reshape(B, C, -1)
    s = cp.einsum("bd,bcd->bc", uq, ut3) / TAU; m = mskg[b]; pm = posg[b]
    s_all = cp.where(m, s, -cp.inf); s_pos = cp.where(pm, s, -cp.inf)
    la = cp.log(cp.exp(s_all - s_all.max(1, keepdims=True)).sum(1)) + s_all.max(1); lp = cp.log(cp.exp(s_pos - s_pos.max(1, keepdims=True)).sum(1)) + s_pos.max(1)
    L = float((la - lp).mean())
    if not train: return L
    pa = cp.exp(s_all - la[:, None]); pp = cp.exp(s_pos - lp[:, None]); gs = (pa - pp) / B / TAU
    duq = cp.einsum("bc,bcd->bd", gs, ut3); dut = (gs[:, :, None] * uq[:, None, :]).reshape(B * C, -1)
    G = {k: cp.zeros_like(v) for k, v in P.items()}; bwd(duq, cq, G); bwd(dut, cT, G); return L, G
step = 0; lr = LR; best = (1e9, None); hist = []
if SEL == "scopedev":
    names_ = V.scope_names(); dev_ = V.scope_split(); isdev_ = np.array([n in dev_ for n in names_])
    lab_ = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
    fam_ = np.array([lab_[n] for n in names_]); sf_ = np.array([".".join(x.split(".")[:3]) for x in fam_])
    XS = np.hstack([V.l2(V.scope_tier0(names_).astype(np.float32)), np.sqrt(0.5) * np.load("/dev/shm/zerop_master/p1/z3_scope.npy").astype(np.float32)]) - mu
    qd = np.where(isdev_)[0]; posm = (sf_[qd][:, None] == sf_[None, :]) & (fam_[qd][:, None] != fam_[None, :]); npos_ = posm.sum(1); ok_ = npos_ > 0
    XSg = g(XS.astype(np.float32)); posg_ = g(posm); qdg = g(qd)
    def dev_recall():
        u, _ = fwd(XSg); Sm = u[qdg] @ u.T; Sm[cp.arange(len(qd)), qdg] = -cp.inf
        t = cp.argpartition(-Sm, 1000, axis=1)[:, :1000]; hit = cp.take_along_axis(posg_, t, 1).sum(1)
        return float(cp.asnumpy(hit)[ok_].astype(float).__truediv__(npos_[ok_]).mean())
    r0 = dev_recall(); print("SCOPe DEV sf recall@1000 at start:", round(r0, 4), flush=True)
    best = (-r0, {k: cp.asnumpy(v) for k, v in P.items()}, -1)   # the starting map is a candidate too (epoch -1)
for ep in range(12):
    rng.shuffle(trn); tl = []
    for i in range(0, len(trn), 32):
        L, G = loss_batch(trn[i:i + 32]); tl.append(L); step += 1
        for k in P:
            Mo[k] = 0.9 * Mo[k] + 0.1 * G[k]; Ve[k] = 0.999 * Ve[k] + 0.001 * G[k] ** 2
            P[k] -= lr * (Mo[k] / (1 - 0.9 ** step)) / (cp.sqrt(Ve[k] / (1 - 0.999 ** step)) + 1e-8)
            if WD and k != "b1": P[k] -= lr * WD * (P[k] - (cp.eye(768, dtype=cp.float32) if (k == "A" and INIT != "pca") else 0))
    vl = np.mean([loss_batch(val[i:i + 64], False) for i in range(0, len(val), 64)])
    crit = vl if SEL != "scopedev" else -dev_recall()
    hist.append((ep, float(np.mean(tl)), float(vl), float(crit))); print(f"epoch {ep} train {np.mean(tl):.4f} val {vl:.4f} crit {crit:.4f}", flush=True)
    if crit < best[0]: best = (crit, {k: cp.asnumpy(v) for k, v in P.items()}, ep)
# baseline: validation loss of the plain summed vector (identity map) for reference
def base_val():
    Ls = []
    for i in range(0, len(val), 64):
        b = g(val[i:i + 64]); B = len(b); uq = Xqg[b] + g(mu); uq /= cp.linalg.norm(uq, axis=1, keepdims=True); ut = Xtg[cidg[b].ravel()] + g(mu); ut /= cp.linalg.norm(ut, axis=1, keepdims=True)
        s = cp.einsum("bd,bcd->bc", uq, ut.reshape(B, C, -1)) / TAU; m = mskg[b]; pm = posg[b]
        sa = cp.where(m, s, -cp.inf); sp = cp.where(pm, s, -cp.inf)
        Ls.append(float((cp.log(cp.exp(sa - sa.max(1, keepdims=True)).sum(1)) + sa.max(1) - cp.log(cp.exp(sp - sp.max(1, keepdims=True)).sum(1)) - sp.max(1)).mean()))
    return float(np.mean(Ls))
bv = base_val(); print("val loss of the plain summed vector:", round(bv, 4), flush=True)
np.savez(outp, mu=mu, H=H, tau=TAU, best_epoch=best[2], **best[1])
json.dump({"history": hist, "best_epoch": best[2], "best_val": float(best[0]), "base_val_sum_vector": bv, "H": H, "tau": TAU, "init": INIT, "wd": WD, "lr": LR, "select": SEL}, open(outp.replace(".npz", ".json"), "w"), indent=1)
