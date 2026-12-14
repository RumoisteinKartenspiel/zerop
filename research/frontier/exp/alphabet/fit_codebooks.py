"""Fit codebooks on a residue subsample (all domains or half the superfamilies) and encode all residues.

Outputs cb/<name>.npz with: kind, codebook arrays, codes (Nres x n_codebooks int32, code 0 = invalid row),
recon_unit (bool: whether reconstruction is renormalized). Usage: fit_codebooks.py [all|halfA] names...
"""
import sys, time
import numpy as np
from alpha import S, spherical_kmeans, kmeans_l2, _argmax_dot, _argmin_l2, EXP

CB = EXP / "cb"; CB.mkdir(exist_ok=True)
NFIT = 400_000


def split_halves():
    s = S(); sfs = np.unique(s.sf); rng = np.random.default_rng(12345)
    A = set(rng.choice(sfs, len(sfs) // 2, replace=False))
    domA = np.array([x in A for x in s.sf])
    return domA


def fit_mask(which):
    s = S(); ok = s.valid.copy()
    if which == "halfA":
        ok &= split_halves()[s.dom]
    return ok


def fit_rows(which):
    s = S(); idx = np.where(fit_mask(which))[0]
    rng = np.random.default_rng(7)
    return s.X[rng.choice(idx, min(NFIT, len(idx)), replace=False)]


def pca_rot(Xf):
    mu = Xf.mean(0); U, sv, Vt = np.linalg.svd(Xf - mu, full_matrices=False)
    return mu, Vt  # rows = principal axes


def fit(name, which):
    s = S(); Xf = fit_rows(which); X = s.X; v = s.valid
    t = time.time(); out = {}
    kind, arg = name.split("_")[0], name.split("_")[1]
    codes = np.zeros((len(X), 1), np.int32)
    if kind == "vq":                       # spherical k-means, K = arg; code 0 reserved for invalid
        K = int(arg); C = spherical_kmeans(Xf, K - 1 if K <= 64 else K, iters=30 if K < 4096 else 20)
        a, _ = _argmax_dot(X[v], C); codes[v, 0] = a + 1
        out["C"] = C
    elif kind == "vqaa":                   # vqaa_K: separate spherical k-means per amino acid (code absorbs aa)
        K = int(arg); from rate import aa_index
        aidx = aa_index(); okf = fit_mask(which); rng = np.random.default_rng(11)
        C = np.zeros((21 * K, 55), np.float32)
        for a in range(21):
            rows = np.where(okf & (aidx == a))[0]
            if len(rows) == 0:
                continue
            Xa = s.X[rng.choice(rows, min(len(rows), NFIT // 10), replace=False)]
            Ka = min(K, max(1, len(Xa) // 20))
            Ca = spherical_kmeans(Xa, Ka, iters=30, seed=a); C[a * K:a * K + Ka] = Ca
            sel = v & (aidx == a); ca, _ = _argmax_dot(X[sel], Ca); codes[sel, 0] = ca + 1
        out["C"] = C; out["K"] = K
    elif kind in ("pq", "opq"):            # pq_2x256 / pq_4x256 on PCA-rotated, dims interleaved by variance
        m = int(arg.split("x")[0]); K = int(arg.split("x")[1])
        mu, Vt = pca_rot(Xf)
        # greedy balanced assignment of PCA dims to m groups by eigen-energy
        var = ((Xf - mu) @ Vt.T).var(0); groups = [[] for _ in range(m)]; energy = np.zeros(m)
        for d in np.argsort(-var):
            g = int(np.argmin(energy + 1e9 * (np.array([len(x) for x in groups]) >= -(-55 // m))))
            groups[g].append(d); energy[g] += var[d]
        R = np.concatenate([Vt[g] for g in groups]); dims = np.cumsum([0] + [len(g) for g in groups])
        Zf = (Xf - mu) @ R.T; Z = (X[v] - mu) @ R.T
        codes = np.zeros((len(X), m), np.int32); cbs = []
        for j in range(m):
            Cj = kmeans_l2(Zf[:, dims[j]:dims[j + 1]].copy(), K, iters=25, seed=j)
            codes[v, j] = _argmin_l2(np.ascontiguousarray(Z[:, dims[j]:dims[j + 1]]), Cj); cbs.append(Cj)
        out.update(mu=mu, R=R, dims=dims, **{f"C{j}": c for j, c in enumerate(cbs)})
        codes[~v] = -1
    elif kind == "rvq":                    # rvq_2x256: stage1 spherical, later stages L2 on residuals
        m = int(arg.split("x")[0]); K = int(arg.split("x")[1])
        codes = np.zeros((len(X), m), np.int32)
        C0 = spherical_kmeans(Xf, K, iters=30); a, _ = _argmax_dot(X[v], C0); codes[v, 0] = a
        af, _ = _argmax_dot(Xf, C0); Rf = Xf - C0[af]; Rv = X[v] - C0[a]; cbs = [C0]
        for j in range(1, m):
            Cj = kmeans_l2(Rf, K, iters=25, seed=j); aj = _argmin_l2(Rv, Cj); codes[v, j] = aj
            Rf = Rf - Cj[_argmin_l2(Rf, Cj)]; Rv = Rv - Cj[aj]; cbs.append(Cj)
        out.update(**{f"C{j}": c for j, c in enumerate(cbs)})
        codes[~v] = -1
    np.savez(CB / f"{name}.{which}.npz", codes=codes, kind=kind, **out)
    print(f"fit {name} {which} {time.time() - t:.0f}s", flush=True)


def reconstruct(name, which, unit=True):
    """Reconstruction vectors (Nres x 55) for an npz codebook. unit=True renormalizes (engine-native)."""
    z = np.load(CB / f"{name}.{which}.npz"); codes = z["codes"]; kind = str(z["kind"]); s = S()
    V = np.zeros((len(codes), 55), np.float32); v = s.valid
    if kind == "vqaa":
        from rate import aa_index
        K = int(z["K"]); idx = aa_index()[v] * K + codes[v, 0] - 1; V[v] = z["C"][idx]
    elif kind == "vq" and unit:
        V[v] = z["C"][codes[v, 0] - 1]
    elif kind == "vq":   # cell mean E[x|code] (norm < 1 for diffuse cells), from the fitting rows' assignment
        from alpha import cell_means
        Kc = len(z["C"]); Xf = fit_rows(which); af, _ = _argmax_dot(Xf, z["C"])
        M, _ = cell_means(Xf, af, Kc); V[v] = M[codes[v, 0] - 1]
    elif kind in ("pq", "opq"):
        dims = z["dims"]; Zr = np.zeros((v.sum(), 55), np.float32)
        for j in range(len(dims) - 1):
            Zr[:, dims[j]:dims[j + 1]] = z[f"C{j}"][codes[v, j]]
        V[v] = Zr @ z["R"] + z["mu"]
    elif kind == "rvq":
        j = 0
        while f"C{j}" in z:
            V[v] += z[f"C{j}"][codes[v, j]]; j += 1
    if unit:
        n = np.linalg.norm(V, axis=1, keepdims=True); V = np.where(n > 0, V / np.maximum(n, 1e-12), 0)
    return V.astype(np.float32)


if __name__ == "__main__":
    which = sys.argv[1]
    for nm in sys.argv[2:]:
        fit(nm, which)


def lut_tables(name, which, unit=True):
    """Additive LUT stages + codes (Nres, nst) for the LUT engine; the last row of every stage is a zero
    vector used for invalid residues. Reconstruction = sum of stage rows = reconstruct(name, which, unit)
    for vq (unit or cell-mean) and the unnormalized reconstruction for pq/rvq."""
    z = np.load(CB / f"{name}.{which}.npz"); codes = z["codes"]; kind = str(z["kind"]); s = S(); v = s.valid
    if kind == "vqaa":
        from rate import aa_index
        K = int(z["K"]); c = codes[:, 0].astype(np.int64)
        idx = np.where(c > 0, 1 + aa_index() * K + c - 1, 0)
        return [np.vstack([np.zeros((1, 55), np.float32), z["C"]])], idx[:, None]
    if kind == "vq":
        if unit:
            C = z["C"]
        else:
            from alpha import cell_means
            Xf = fit_rows(which); af, _ = _argmax_dot(Xf, z["C"]); C, _ = cell_means(Xf, af, len(z["C"]))
        T = np.vstack([np.zeros((1, 55), np.float32), C])
        return [T], codes[:, :1].copy()
    tables = []; out = codes.copy()
    nst = codes.shape[1]
    for j in range(nst):
        if kind in ("pq", "opq"):
            d = z["dims"]; T = z[f"C{j}"] @ z["R"][d[j]:d[j + 1]]
            if j == 0:
                T = T + z["mu"]
        else:
            T = z[f"C{j}"]
        K = len(T); tables.append(np.vstack([T, np.zeros((1, 55), np.float32)]).astype(np.float32))
        out[~v, j] = K
    return tables, out
