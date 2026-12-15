"""Stage-1 representations for phase 1 (all fitted parts trained on SCOPe40 DEV-fold domains only).

Representations (per entry):
  t0     zerop 512-D pooled vector (zero-fit, upstream), L2-normalised
  z3     3Di vector: smoothed 3Di 3-mer counts (mat3di, tau 3) -> sqrt -> L2 -> centre (DEV mean) -> SVD-256 basis
         fitted on DEV domains -> L2 -> int8 -> L2   (recipe of the FoldFusion notes; basis now fold-disjoint)
  sum    [t0, sqrt(w) z3]  => cos = cos(t0) + w cos(z3)
  itq    sign bits after PCA + ITQ rotation fitted on DEV (any of the above)
CSLS:   score(q,t) = sim(q,t) - a * r_t, r_t = mean sim of t to its k nearest DB entries (unsupervised, DB-internal).
"""
import numpy as np, os, struct
from pathlib import Path

PREP = Path("/home/noahh/frontier_testbed/data/prep")
SPLIT = Path("/home/noahh/frontier_testbed/zerop_master/phase0/split")
EXT = Path("/home/noahh/frontier_testbed/zerop_master/phase1/ext")
A3 = "ACDEFGHIKLMNPQRSTVWY"


def l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def read_fsdb(path, keys_order=None):
    """Foldseek/MMseqs text DB -> dict key -> str (strips trailing newline+NUL)."""
    data = np.memmap(path, np.uint8, "r")
    out = {}
    for line in open(str(path) + ".index"):
        k, o, l = line.split()
        o, l = int(o), int(l)
        out[int(k)] = bytes(data[o:o + l - 2]).decode()
    return out


def read_mat(p=EXT / "mat3di.out"):
    rows = [l.split() for l in open(p) if not l.startswith("#")]
    cols = rows[0]; M = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    ix = [cols.index(c) for c in A3 + "X"]
    return M[np.ix_(ix, ix)]


_ENC = np.full(256, 20, np.uint8)
for _i, _c in enumerate(A3):
    _ENC[ord(_c)] = _i


def kmer3(seqs):
    X = np.zeros((len(seqs), 8000), np.float32)
    for n, s in enumerate(seqs):
        a = _ENC[np.frombuffer(s.encode(), np.uint8)]
        if len(a) < 3: continue
        L = len(a) - 2; code = np.zeros(L, np.int64); ok = np.ones(L, bool)
        for g in range(3):
            x = a[g:g + L]; ok &= x < 20; code = code * 20 + np.minimum(x, 19)
        X[n] = np.bincount(code[ok], minlength=8000)
    return X


def smooth_factor(S, tau=3.0):
    E = np.exp(S[:20, :20] / tau); E = (E + E.T) / 2
    w, V = np.linalg.eigh(E); w = np.clip(w, 0, None)
    return (V * np.sqrt(w)) @ V.T


def smooth(X, F, k=3):
    N = X.shape[0]; T = X.reshape((N,) + (20,) * k)
    for ax in range(1, k + 1):
        T = np.moveaxis(np.tensordot(T, F, axes=([ax], [0])), -1, ax)
    return np.ascontiguousarray(T.reshape(N, -1), dtype=np.float32)


class Z3Model:
    """3Di vector model; fit() on DEV 3Di strings, transform() anything (fixed, shipped tables)."""
    def __init__(self, dim=256, tau=3.0):
        self.dim = dim; self.F = smooth_factor(read_mat(), tau)

    def raw(self, seqs, chunk=20000):
        out = []
        for i in range(0, len(seqs), chunk):
            out.append(l2(np.sqrt(np.maximum(smooth(kmer3(seqs[i:i + chunk]), self.F), 0))))
        return np.concatenate(out) if out else np.zeros((0, 8000), np.float32)

    def fit(self, seqs):
        from sklearn.utils.extmath import randomized_svd
        X = self.raw(seqs); self.mu = X.mean(0)
        U, s, Vt = randomized_svd(X - self.mu, self.dim, n_iter=4, random_state=0)
        self.V = Vt.T.astype(np.float32)
        P = l2((X - self.mu) @ self.V); self.clip = float(np.percentile(np.abs(P), 99.9))
        return self

    def transform(self, seqs, int8=False):
        P = l2((self.raw(seqs) - self.mu) @ self.V)
        q = np.clip(np.round(P / self.clip * 127), -127, 127).astype(np.int8)
        return q if int8 else l2(q.astype(np.float32))

    def save(self, p):
        np.savez(p, mu=self.mu, V=self.V, clip=self.clip, F=self.F)

    @classmethod
    def load(cls, p):
        z = np.load(p); m = cls.__new__(cls); m.mu, m.V, m.clip, m.F = z["mu"], z["V"], float(z["clip"]), z["F"]; m.dim = m.V.shape[1]
        return m


class ITQ:
    """PCA to nbits (centred on DEV mean) + ITQ rotation (Gong & Lazebnik), fitted on DEV vectors."""
    def __init__(self, nbits=256, iters=50, seed=0):
        self.nbits, self.iters, self.seed = nbits, iters, seed

    def fit(self, X):
        self.mu = X.mean(0); Xc = X - self.mu
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.P = Vt[:self.nbits].T.astype(np.float32)
        V = Xc @ self.P
        rng = np.random.default_rng(self.seed); R, _ = np.linalg.qr(rng.standard_normal((self.nbits, self.nbits)))
        for _ in range(self.iters):
            B = np.sign(V @ R); B[B == 0] = 1
            u, _, vt = np.linalg.svd(B.T @ V); R = (u @ vt).T
        self.R = R.astype(np.float32)
        return self

    def project(self, X):
        return (X - self.mu) @ self.P @ self.R

    def codes(self, X):
        return (self.project(X) > 0)

    def pack(self, X):
        return np.packbits(self.codes(X), axis=1)


def scope_names():
    return open(SPLIT / "scope11202_all.txt").read().split()


def scope_split():
    dev = set(open(SPLIT / "scope11202_dev.txt").read().split())
    return dev


def scope_tier0(names):
    zn = (PREP / "set.names.txt").read_text().split(); zp = {n: i for i, n in enumerate(zn)}
    T = np.fromfile(PREP / "set.tier0.bin", np.float32).reshape(-1, 512)
    return l2(T[[zp[n] for n in names]])


def scope_3di(names, fsdb="/dev/shm/zerop_master/fs_scope/db"):
    look = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open(fsdb + ".lookup")}
    ss = read_fsdb(fsdb + "_ss")
    return [ss[look[n]] for n in names]
