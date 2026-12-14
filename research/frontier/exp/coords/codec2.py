"""Unified closed-loop coder with optional long-history predictor and beam (trellis) RDO.

Extends codec.py:
  * Predictor: the direction of the next atom is predicted from the six previous DECODED atoms
    (local coords of atoms i-6..i-4 and the frame geometry of i-3, i-2 in the frame of i-3..i-1),
    with one ridge regression per context bucket (previous alpha/phi), shrunk to a global regression.
    The sphere quantizer is then rotated so that the predicted direction is its pole (alpha' = 0):
    "continue as predicted" becomes the most probable symbol; the density model learns the spread
    around it per context.  Entries' first 6 residues and residues next to a segment break use the
    plain frame (flagged in the context).
  * Beam search over B partial decodings per entry (B=1 = greedy RDO), J = sum |err|^2 + lambda*bits.
Bitstream side information (entry start, breaks, segment positions) is identical to codec.py.
"""
import math
import numpy as np
from codec import refine_with_counts
from codec import (R0, TWO_PI, SphQ, Model, DensityModel, ctx1_of, cls2_of, frames, gamma_bits, unit,
                   SPECIAL, encode as encode_v1)

NF = 13


def rot_to_pole(u):
    """Orthonormal R (n,3,3) with R[:, :, 0] = u, deterministic in u."""
    ref = np.where(np.abs(u[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[0, 1.0, 0]]))
    v = unit(np.cross(ref, u)); w = np.cross(u, v)
    return np.stack([u, v, w], -1)


class Predictor:
    def __init__(self, beta=50.0, ridge=1e-2):
        self.beta, self.ridge = beta, ridge

    def fit(self, F, c1, y):
        X = np.c_[F, np.ones(len(F))]
        d = X.shape[1]
        A = X.T @ X + self.ridge * np.eye(d) * len(X) / 1e4
        self.Wg = np.linalg.solve(A, X.T @ y)
        self.W = np.repeat(self.Wg[None], SPECIAL + 1, 0)
        for k in np.unique(c1):
            m = c1 == k
            Xk, yk = X[m], y[m]
            self.W[k] = np.linalg.solve(Xk.T @ Xk + self.beta * np.eye(d), Xk.T @ yk + self.beta * self.Wg)
        return self

    def predict(self, F, c1):
        X = np.c_[F, np.ones(len(F))]
        return unit(np.einsum("nd,ndk->nk", X, self.W[c1]))


def encode2(packed, Q, model, lam=0.0, B=1, pred=None, collect=False, chunk=1500, mu=0.0):
    """mu > 0 adds mu * |bond-vector error|^2 (error of D[i]-D[i-1]) to the RDO distortion, which makes
    consecutive position errors correlated so bond directions (what the descriptors see) are kept."""
    P_all, SG_all, AAc_all, L_all, _, _ = packed
    Nall = len(L_all)
    Dout = np.zeros_like(P_all)
    bits_out = {k: np.zeros(Nall) for k in ("sym", "r", "start", "brk", "segpos")}
    st = {k: [] for k in ("c2", "cell", "ir", "al", "ph", "F", "c1", "y", "pv")}
    order = np.argsort(L_all)
    for c0 in range(0, Nall, chunk):
        idx = order[c0:c0 + chunk]
        L = L_all[idx]; Lm = int(L.max())
        P, SG, AAc = P_all[idx, :Lm], SG_all[idx, :Lm], AAc_all[idx, :Lm]
        n = len(idx)
        g = encode_v1((P[:, :3], SG[:, :3], AAc[:, :3], np.minimum(L, 3), None, None), Q, model, lam)  # atoms 0..2
        # segpos bits use full L
        brk = np.zeros((n, Lm), bool); brk[:, 1:] = (SG[:, 1:] != SG[:, :-1]) & (SG[:, 1:] >= 0)
        nbrk = brk.sum(1)
        bits_out["segpos"][idx] = gamma_bits(nbrk) + nbrk * np.log2(np.maximum(L, 2))
        bits_out["start"][idx] = g["bits"]["start"]
        H = 6
        D = np.zeros((n, B, H, 3)); D[:, :, H - 3:] = g["D"][:, None, :3]
        valid_hist = np.zeros((n, B), np.int64) + 3        # number of decoded atoms available
        hist = np.zeros((n, Lm, B, 3), np.float32); back = np.zeros((n, Lm, B), np.int16)
        J = np.full((n, B), np.inf); J[:, 0] = 0.0
        acc = {k: np.zeros((n, B)) for k in ("sym", "r", "brk")}
        pa = np.zeros((n, B)); pp = np.zeros((n, B)); psp = np.ones((n, B), bool)
        p2 = np.zeros((n, B)); s2 = np.ones((n, B), bool)
        lastbrk = np.full(n, -100)
        for i in range(3, Lm):
            act = np.nonzero(L > i)[0]
            if len(act) == 0:
                break
            na = len(act); M = na * B
            Dl = D[act].reshape(M, H, 3)
            a, b, c = Dl[:, H - 3], Dl[:, H - 2], Dl[:, H - 1]
            R = frames(a, b, c)
            pt = np.repeat(P[act, i], B, 0)
            x = np.einsum("nji,nj->ni", R, pt - c)
            isb = np.repeat(brk[act, i], B)
            lastbrk[act[brk[act, i]]] = i
            c1 = ctx1_of(pa[act].ravel(), pp[act].ravel(), psp[act].ravel())
            cl2 = cls2_of(p2[act].ravel(), s2[act].ravel())
            Rp = None
            if pred is not None:
                pv = np.repeat((i >= 6) & (lastbrk[act] < i - 6), B)   # full 6-atom history in one segment
                loc = np.einsum("nji,nkj->nki", R, Dl - c[:, None])      # (M,H,3) local coords
                F = np.c_[loc[:, 0], loc[:, 1], loc[:, 2], loc[:, 3, :2], loc[:, 4, :1]]
                u = pred.predict(F, c1)
                u[~pv] = (1.0, 0.0, 0.0)
                Rp = rot_to_pole(u)
                Rp[~pv] = np.eye(3)
                cl2 = np.where(pv, cl2, 6)
                xq = np.einsum("nji,nj->ni", Rp, x)
            else:
                xq = x
            k2 = model.ctx2(c1, cl2, np.repeat(AAc[act, i], B))
            cell, ir, xh = Q.cands(xq)
            if Rp is not None:
                xh = np.einsum("nij,ncj->nci", Rp, xh)
            Cn = cell.shape[1]
            bt = model.bits[k2[:, None], cell] + model.rbits[ir]
            dist = ((xh - x[:, None]) ** 2).sum(-1)
            if mu > 0:
                ep = np.einsum("nji,nj->ni", R, c - np.repeat(P[act, i - 1], B, 0))   # error of atom i-1, local
                dist = dist + mu * (((xh - x[:, None]) - ep[:, None]) ** 2).sum(-1)
            if isb.any():
                q = np.round(x[isb] / Q.delta)
                xh[isb] = (q * Q.delta)[:, None]
                dist[isb] = ((q * Q.delta - x[isb]) ** 2).sum(-1)[:, None]
                bt[isb] = gamma_bits(q.astype(np.int64)).sum(1)[:, None]
                bt[isb, 1:] = 1e9; dist[isb, 1:] = 1e9
            Jc = (J[act].reshape(-1, 1) + dist + lam * bt).reshape(na, B * Cn)
            if B == 1:
                sel = np.argmin(Jc, 1)[:, None]
            else:
                sel = np.argpartition(Jc, B - 1, axis=1)[:, :B]
            Jn = np.take_along_axis(Jc, sel, 1)
            pb = sel // Cn; pc = sel % Cn
            rows = (np.arange(na)[:, None] * B + pb).ravel(); cols = pc.ravel()
            xs = xh[rows, cols]
            newp = c[rows] + np.einsum("nij,nj->ni", R[rows], xs)
            bsel = bt[rows, cols]; isbs = isb[rows]
            rbs = np.where(isbs, 0.0, model.rbits[ir[rows, cols]])
            rr = np.linalg.norm(xs, axis=1)
            al = np.where(isbs, 0.0, np.arccos(np.clip(xs[:, 0] / np.maximum(rr, 1e-9), -1, 1)))
            ph = np.where(isbs, 0.0, np.arctan2(xs[:, 2], xs[:, 1]))
            Dn = np.concatenate([Dl[rows, 1:], newp[:, None]], 1).reshape(na, B, H, 3)
            for k_, add in (("sym", np.where(isbs, 0.0, bsel - rbs)), ("r", rbs), ("brk", np.where(isbs, bsel, 0.0))):
                acc[k_][act] = (acc[k_][act].ravel()[rows] + add).reshape(na, B)
            p2[act] = pp[act].ravel()[rows].reshape(na, B); s2[act] = psp[act].ravel()[rows].reshape(na, B)
            pa[act] = al.reshape(na, B); pp[act] = ph.reshape(na, B); psp[act] = isbs.reshape(na, B)
            D[act] = Dn; J[act] = Jn
            hist[act, i] = newp.reshape(na, B, 3); back[act, i] = pb
            if collect:
                assert B == 1
                nb = ~isb
                st["c2"].append(k2[nb]); st["cell"].append(cell[rows, cols][nb]); st["ir"].append(ir[rows, cols][nb])
                rq = np.linalg.norm(xq, axis=1)
                st["al"].append(np.arccos(np.clip(xq[nb, 0] / np.maximum(rq[nb], 1e-9), -1, 1)))
                st["ph"].append(np.arctan2(xq[nb, 2], xq[nb, 1]))
                if (i >= 6):
                    loc = np.einsum("nji,nkj->nki", R, Dl - c[:, None])
                    F = np.c_[loc[:, 0], loc[:, 1], loc[:, 2], loc[:, 3, :2], loc[:, 4, :1]]
                    ok = nb & ((lastbrk[act] < i - 6))
                    st["F"].append(F[ok]); st["c1"].append(c1[ok]); st["y"].append(unit(x[ok]))
        best = np.argmin(J, 1)
        Dc = np.zeros((n, Lm, 3)); Dc[:, :3] = g["D"][:, :3]
        if B == 1:
            Dc[:, 3:] = hist[:, 3:, 0]
        else:
            for k in range(n):
                bb = best[k]
                for i in range(L[k] - 1, 2, -1):
                    Dc[k, i] = hist[k, i, bb]; bb = back[k, i, bb]
        Dout[idx, :Lm] = Dc
        r_ = np.arange(n)
        for k_ in ("sym", "r", "brk"):
            bits_out[k_][idx] = acc[k_][r_, best]
    out = dict(D=Dout, bits=bits_out)
    if collect:
        out["stats"] = {k: (np.concatenate(v) if v else None) for k, v in st.items()}
    return out


def train2(ptr, Q, lam, order=2, aa=False, use_pred=True, iters=2, beta=(20.0, 20.0), sigma=1.5, B_train=1,
           ecvq=0, beta_c=20.0):
    """iters: density-model passes; ecvq: extra passes that re-estimate P(cell|ctx) from the cells the
    RDO encoder actually chose (backed off to the density model), entropy-constrained-VQ style."""
    m = Model(Q.ncell, Q.nr, order, aa).uniform()
    e = encode2(ptr, Q, m, 0.0, 1, None, collect=True)
    pred = None
    for it in range(iters):
        s = e["stats"]
        if use_pred and pred is None:
            pred = Predictor().fit(s["F"], s["c1"], s["y"])
            e = encode2(ptr, Q, m, 0.0, 1, pred, collect=True); s = e["stats"]
        m = DensityModel(Q, order, aa, *beta, sigma=sigma).fit_density(s["c2"], s["al"], s["ph"], s["ir"])
        if it < iters - 1:
            e = encode2(ptr, Q, m, lam, 1, pred, collect=True)
    if ecvq:
        mdens = m.bits.copy()
        for it in range(ecvq):
            e = encode2(ptr, Q, m, lam, 1, pred, collect=True); s = e["stats"]
            m.bits = mdens.copy()
            m = refine_with_counts(m, s["c2"], s["cell"], beta_c)
    return m, pred
