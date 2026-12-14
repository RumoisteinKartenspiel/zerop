"""Vector codecs for Stage-1: every codec has fit(Xtrain) and returns (decode(X) -> reconstruction in the
query space, bytes_per_entry). Scores are asymmetric: float query . decoded entry (ADC for PQ is
mathematically the same as q . decode(code))."""
import numpy as np


def kmeans(X, K, iters=25, seed=0, spherical=False, init=None):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    C = X[rng.choice(len(X), K, replace=len(X) < K)].copy() if init is None else init.copy()
    xx = (X * X).sum(1)
    for _ in range(iters):
        if spherical:
            a = np.argmax(X @ C.T, 1)
        else:
            d = xx[:, None] - 2 * X @ C.T + (C * C).sum(1)[None]
            a = np.argmin(d, 1)
        Cn = np.zeros_like(C); np.add.at(Cn, a, X); cnt = np.bincount(a, minlength=K)
        empty = cnt == 0
        Cn[~empty] /= cnt[~empty, None]
        if empty.any():  # re-seed empties with random points
            Cn[empty] = X[rng.choice(len(X), empty.sum())]
        if spherical:
            Cn /= np.maximum(np.linalg.norm(Cn, axis=1, keepdims=True), 1e-8)
        C = Cn
    return C


def assign(X, C, spherical=False):
    if spherical:
        return np.argmax(X @ C.T, 1)
    return np.argmin((C * C).sum(1)[None] - 2 * X @ C.T, 1)


# ---- scalar quantization -------------------------------------------------------------------
def sq_fit(Xt, bits, clip=None, per_dim=True):
    """Uniform per-dimension quantizer. Range = [lo, hi] of training data, or a symmetric clip at
    `clip` standard deviations (better for low bits)."""
    if clip is None:
        lo, hi = Xt.min(0), Xt.max(0)
    else:
        mu, sd = Xt.mean(0), Xt.std(0)
        lo, hi = mu - clip * sd, mu + clip * sd
    if not per_dim:
        lo, hi = np.full_like(lo, lo.min()), np.full_like(hi, hi.max())
    n = 2 ** bits

    def dec(X):
        if bits == 1:  # sign-around-mean with per-dim magnitude = E|x-mu|
            mu = Xt.mean(0); m = np.abs(Xt - mu).mean(0)
            return mu + m * np.sign(X - mu)
        step = (hi - lo) / (n - 1)
        q = np.clip(np.round((X - lo) / step), 0, n - 1)
        return lo + q * step
    return dec


def pca_fit(Xt, center=True):
    mu = Xt.mean(0) if center else np.zeros(Xt.shape[1], np.float32)
    U, s, Vt = np.linalg.svd(Xt - mu, full_matrices=False)
    return mu, Vt.astype(np.float32), s


def rand_rot(D, seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((D, D)))
    return q.astype(np.float32)


# ---- PQ / OPQ ------------------------------------------------------------------------------
def pq_fit(Xt, M, K=256, iters=20, seed=0):
    D = Xt.shape[1]; ds = D // M
    Cs = [kmeans(Xt[:, m * ds:(m + 1) * ds], K, iters, seed + m) for m in range(M)]
    return Cs


def pq_encode(X, Cs):
    ds = X.shape[1] // len(Cs)
    return np.stack([assign(X[:, m * ds:(m + 1) * ds], C) for m, C in enumerate(Cs)], 1)


def pq_decode(codes, Cs):
    return np.concatenate([C[codes[:, m]] for m, C in enumerate(Cs)], 1)


def opq_fit(Xt, M, K=256, outer=8, iters=10, seed=0):
    """Non-parametric OPQ (Ge et al.): alternate PQ on rotated data and Procrustes rotation."""
    D = Xt.shape[1]
    R = np.eye(D, dtype=np.float32)
    # start from a PCA rotation with eigenvalue allocation (balanced variance across subspaces)
    mu, Vt, s = pca_fit(Xt, center=False)
    order = np.zeros(D, int); ds = D // M; buckets = [[] for _ in range(M)]; prod = np.zeros(M)
    var = s ** 2
    for i in range(D):  # greedy eigen-allocation
        cand = [m for m in range(M) if len(buckets[m]) < ds]
        m = min(cand, key=lambda m: prod[m]); buckets[m].append(i); prod[m] += np.log(var[i] + 1e-12)
    perm = np.concatenate(buckets)
    R = Vt[perm].T.astype(np.float32)   # X @ R
    Cs = None
    for o in range(outer):
        Z = Xt @ R
        Cs = pq_fit(Z, M, K, iters, seed + 100 * o) if Cs is None else [kmeans(Z[:, m * ds:(m + 1) * ds], K, iters, init=C) for m, C in enumerate(Cs)]
        Y = pq_decode(pq_encode(Z, Cs), Cs)
        U, _, Vt2 = np.linalg.svd(Xt.T @ Y)
        R = (U @ Vt2).astype(np.float32)
    Z = Xt @ R
    Cs = [kmeans(Z[:, m * ds:(m + 1) * ds], K, iters, init=C) for m, C in enumerate(Cs)]
    return R, Cs


def rq_fit(Xt, M, K=256, iters=20, seed=0):
    """Residual quantization: M stages of K centroids on the full vector."""
    R = Xt.copy(); Cs = []
    for m in range(M):
        C = kmeans(R, K, iters, seed + m); a = assign(R, C); R = R - C[a]; Cs.append(C)
    return Cs


def rq_decode_full(X, Cs):
    R = X.copy(); Y = np.zeros_like(X)
    for C in Cs:
        a = assign(R, C); Y += C[a]; R -= C[a]
    return Y


# ---- ITQ -----------------------------------------------------------------------------------
def itq_fit(Xt, nbits, iters=50, seed=0):
    mu, Vt, s = pca_fit(Xt)
    P = Vt[:nbits].T                       # D x b
    V = (Xt - mu) @ P
    R = rand_rot(nbits, seed)
    for _ in range(iters):
        B = np.sign(V @ R); B[B == 0] = 1
        U, _, Wt = np.linalg.svd(B.T @ V)
        R = (U @ Wt).T.astype(np.float32)
    W = P @ R                              # D x b projection then sign
    return mu, W
