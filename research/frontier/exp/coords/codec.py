"""Closed-loop predictive lossy coders for C-alpha traces (exp/coords).

Every atom i >= 3 is coded in the local frame of the three previously DECODED atoms
(a, b, c) = (D[i-3], D[i-2], D[i-1]):  e1 = unit(c-b), n = unit((b-a) x e1), m = n x e1.
The true position p_i is expressed in that frame (x = R^T (p_i - c)), quantized, and the decoder
places D[i] = c + R x_hat, so the error of every atom is just its own quantization error (no drift).

Quantizers (one symbol per residue):
  SphQ(delta)   near-uniform cells of size ~delta on the sphere of radius 3.8 A in (alpha, phi)
                (alpha = deflection from the previous bond = 180 deg - virtual bond angle,
                phi = virtual dihedral), plus a separate bond-length symbol ir = round((r-3.8)/delta_r).
  VQ(K)         k-means codebook of K points in the 3-D local frame (radius included).

Entropy model (static, trained on half A of the domains, evaluated on half B): the angle/VQ symbol is
coded with P(cell | context), context = bucket of the previous decoded (alpha, phi) (10 x 20 deg),
optionally the 60-deg phi class of the residue before that, optionally the amino acid class
(G / P / other) of residue i (the sequence is stored anyway). Hierarchical back-off smoothing
P2 -> P1 (previous-residue context only) -> P0 (marginal) -> uniform. The rate is the ideal code
length -log2 P under this model (a range/ANS coder adds < 0.01 bit/symbol plus a per-entry flush).

Rate-distortion optimised quantization (RDOQ): the chosen candidate minimizes
|x_hat - x|^2 + lambda * bits(candidate | context) among the 3x3 (x3 for r) neighbouring cells
(or the 8 nearest codewords for VQ).  lambda = 0 is plain nearest-cell quantization.

Side information, all counted in the rate:
  - entry start: atom 0 at the origin, atom 1 on +x, atom 2 in the xy plane (rigid motion is free:
    descriptors, lDDT and TM-score are invariant), coded as r1, (alpha2, r2) with Elias-gamma codes;
  - segment breaks (seg id changes): break count per entry (gamma), positions (log2 L each), and the
    jump vector in the local frame on a grid of step delta_jump (signed Elias-gamma per component);
  - the per-entry entropy-coder flush is reported separately (not in bits/res).
"""
import math
import numpy as np

R0 = 3.8
TWO_PI = 2 * math.pi


def gamma_bits(q):
    """Signed Elias-gamma length for integer arrays."""
    a = np.abs(np.asarray(q, np.int64))
    return 2 * np.floor(np.log2(a + 1)) + 1 + (a > 0)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def frames(a, b, c):
    e1 = c - b
    z = np.linalg.norm(e1, axis=-1) < 1e-6          # coincident decoded atoms (zero jump)
    if z.any():
        e1 = e1.copy(); e1[z] = (1.0, 0.0, 0.0)
    e1 = unit(e1)
    n = np.cross(b - a, e1)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    bad = (nn[:, 0] < 1e-6)
    if bad.any():   # degenerate (collinear) frame: any perpendicular
        alt = np.where(np.abs(e1[bad, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        n[bad] = np.cross(alt, e1[bad]); nn[bad] = np.linalg.norm(n[bad], axis=-1, keepdims=True)
    n = n / nn
    m = np.cross(n, e1)
    return np.stack([e1, m, n], axis=-1)   # (n,3,3): columns are the axes; world = R @ local


def canonicalize(ca):
    """Rigid motion: p0 -> 0, p1 on +x, p2 in xy plane (y >= 0). Returns (canonical coords, R, t)."""
    ca = np.asarray(ca, np.float64)
    t = ca[0].copy(); X = ca - t
    if len(X) < 3:
        return X, np.eye(3), t
    e1 = unit(X[1]); v = X[2] - e1 * (X[2] @ e1)
    if np.linalg.norm(v) < 1e-6:
        v = np.cross(e1, [0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.cross(e1, [1.0, 0, 0])
    e2 = unit(v); e3 = np.cross(e1, e2)
    R = np.stack([e1, e2, e3])          # rows
    return X @ R.T, R, t


# ----------------------------------------------------------------------------------- quantizers
class SphQ:
    def __init__(self, delta, rratio=1.0, nb=1):
        self.delta = delta; self.dA = delta / R0; self.dr = delta * rratio
        self.nA = int(math.floor(math.pi / self.dA)) + 1
        al = np.minimum(np.arange(self.nA) * self.dA, math.pi)
        self.nphi = np.maximum(1, np.round(TWO_PI * R0 * np.sin(al) / delta)).astype(np.int64)
        self.off = np.r_[0, np.cumsum(self.nphi)]
        self.ncell = int(self.off[-1])
        self.M = int(math.ceil(2.0 / self.dr))
        self.nr = 2 * self.M + 1
        self.nb = nb
        self.name = f"sph{delta:g}"

    def cands(self, x):
        """x (n,3) local -> cell (n,C), ir (n,C), xhat (n,C,3)."""
        r = np.linalg.norm(x, axis=1)
        al = np.arccos(np.clip(x[:, 0] / np.maximum(r, 1e-9), -1, 1))
        ph = np.arctan2(x[:, 2], x[:, 1])
        ia0 = np.round(al / self.dA).astype(np.int64)
        ir0 = np.round((r - R0) / self.dr).astype(np.int64)
        cells, als, phs = [], [], []
        k = self.nb
        for da in range(-k, k + 1):
            ia = np.clip(ia0 + da, 0, self.nA - 1)
            npf = self.nphi[ia]
            ip0 = np.round(ph / TWO_PI * npf).astype(np.int64)
            for dp in range(-k, k + 1):
                ip = np.mod(ip0 + dp, npf)
                cells.append(self.off[ia] + ip); als.append(np.minimum(ia * self.dA, math.pi)); phs.append(ip * TWO_PI / npf)
        cells = np.stack(cells, 1); als = np.stack(als, 1); phs = np.stack(phs, 1)
        irs = np.stack([np.clip(ir0 + d, -self.M, self.M) for d in (-1, 0, 1)], 1)
        C = cells.shape[1]
        cell = np.repeat(cells, 3, axis=1); a = np.repeat(als, 3, axis=1); p = np.repeat(phs, 3, axis=1)
        ir = np.tile(irs, (1, C))
        rr = R0 + ir * self.dr
        xh = np.stack([rr * np.cos(a), rr * np.sin(a) * np.cos(p), rr * np.sin(a) * np.sin(p)], -1)
        return cell, ir + self.M, xh

    def angles_of_cell(self, cell):
        ia = np.searchsorted(self.off, cell, side="right") - 1
        ip = cell - self.off[ia]
        return np.minimum(ia * self.dA, math.pi), ip * TWO_PI / self.nphi[ia]


class VQ:
    def __init__(self, centers, ncand=8):
        self.c = np.asarray(centers, np.float64); self.ncell = len(self.c); self.nr = 1
        self.ncand = min(ncand, self.ncell); self.name = f"vq{self.ncell}"
        self.c2 = (self.c ** 2).sum(1)
        r = np.linalg.norm(self.c, axis=1)
        self.al = np.arccos(np.clip(self.c[:, 0] / r, -1, 1)); self.ph = np.arctan2(self.c[:, 2], self.c[:, 1])

    def cands(self, x):
        d = self.c2[None] - 2 * x @ self.c.T
        idx = np.argpartition(d, self.ncand - 1, axis=1)[:, :self.ncand] if self.ncand < self.ncell else np.tile(np.arange(self.ncell), (len(x), 1))
        return idx, np.zeros_like(idx), self.c[idx]

    def angles_of_cell(self, cell):
        return self.al[cell], self.ph[cell]


# ----------------------------------------------------------------------------------- contexts
NB_A, NB_P, NB_C2 = 18, 18, 7
SPECIAL = NB_A * NB_P   # context of a residue following an entry start or a segment break


def ctx1_of(prev_a, prev_p, prev_special):
    ia = np.minimum((prev_a / math.radians(10)).astype(np.int64), NB_A - 1)
    ip = np.mod(((prev_p + math.pi) / math.radians(20)).astype(np.int64), NB_P)
    return np.where(prev_special, SPECIAL, ia * NB_P + ip)


def cls2_of(p2, special2):
    c = np.mod(((p2 + math.pi) / math.radians(60)).astype(np.int64), 6)
    return np.where(special2, 6, c)


class Model:
    """Static context model for the per-residue symbol and the bond-length symbol."""

    def __init__(self, ncell, nr, order=2, aa=False, beta1=8.0, beta2=8.0):
        self.ncell, self.nr, self.order, self.aa = ncell, nr, order, aa
        self.n1 = SPECIAL + 1
        self.n2 = self.n1 * (NB_C2 if order >= 2 else 1) * (3 if aa else 1)
        self.beta1, self.beta2 = beta1, beta2
        self.bits = None; self.rbits = None

    def ctx2(self, c1, c2cls, aacls):
        k = c1
        if self.order >= 2:
            k = k * NB_C2 + c2cls
        if self.aa:
            k = k * 3 + aacls
        return k

    def parent(self):
        k = np.arange(self.n2)
        if self.aa:
            k = k // 3
        if self.order >= 2:
            k = k // NB_C2
        return k

    def fit(self, c2, cell, ir):
        """Counts -> -log2 P tables (float32, n2 x ncell)."""
        ncell = self.ncell
        C0 = np.bincount(cell, minlength=ncell).astype(np.float64)
        P0 = (C0 + 0.02) / (C0.sum() + 0.02 * ncell)
        par = self.parent()
        c1 = par[c2]
        C1 = np.bincount(c1 * ncell + cell, minlength=self.n1 * ncell).reshape(self.n1, ncell).astype(np.float64)
        P1 = (C1 + self.beta1 * P0[None]) / (C1.sum(1, keepdims=True) + self.beta1)
        if self.n2 == self.n1:
            P2 = P1
        else:
            C2 = np.bincount(c2 * ncell + cell, minlength=self.n2 * ncell).reshape(self.n2, ncell).astype(np.float32)
            P2 = (C2 + self.beta2 * P1[par].astype(np.float32)) / (C2.sum(1, keepdims=True) + self.beta2)
        self.bits = (-np.log2(P2)).astype(np.float32)
        Cr = np.bincount(ir, minlength=self.nr).astype(np.float64)
        self.rbits = (-np.log2((Cr + 0.05) / (Cr.sum() + 0.05 * self.nr))).astype(np.float32)
        return self

    def uniform(self):
        self.bits = np.full((self.n2, self.ncell), math.log2(self.ncell), np.float32)
        self.rbits = np.full(self.nr, math.log2(self.nr), np.float32)
        return self

    def table_bytes(self):
        return int(self.n2 * self.ncell * 2 + self.nr * 2)   # e.g. 16-bit frequencies


# ----------------------------------------------------------------------------------- coder
AA_CLS = {"G": 0, "P": 1}


def pack(ca_list, seg_list, seq_list):
    N = len(ca_list); L = np.array([len(c) for c in ca_list]); Lm = L.max()
    P = np.zeros((N, Lm, 3)); SG = np.full((N, Lm), -1, np.int64); AAc = np.full((N, Lm), 2, np.int64)
    Rs, ts = [], []
    for k, (c, s, q) in enumerate(zip(ca_list, seg_list, seq_list)):
        X, R, t = canonicalize(c); P[k, :len(c)] = X; SG[k, :len(c)] = s; Rs.append(R); ts.append(t)
        AAc[k, :len(c)] = [AA_CLS.get(ch, 2) for ch in q]
    return P, SG, AAc, L, Rs, ts


def encode(packed, Q, model, lam=0.0, djump=None, collect=False):
    """Closed-loop encode all entries in parallel over residue index. Returns dict with decoded
    canonical coords D (N,Lm,3), bit accounting and (optionally) symbol statistics."""
    P, SG, AAc, L, _, _ = packed
    N, Lm, _ = P.shape
    djump = djump or max(Q.delta if hasattr(Q, "delta") else 0.3, 0.05)
    D = np.zeros_like(P)
    bits = dict(sym=np.zeros(N), r=np.zeros(N), start=np.zeros(N), brk=np.zeros(N), segpos=np.zeros(N))
    st = dict(c2=[], cell=[], ir=[], al=[], ph=[])
    prev_a = np.zeros(N); prev_p = np.zeros(N); prev_sp = np.ones(N, bool)
    p2 = np.zeros(N); sp2 = np.ones(N, bool)
    brk = np.zeros((N, Lm), bool); brk[:, 1:] = (SG[:, 1:] != SG[:, :-1]) & (SG[:, 1:] >= 0)
    nbrk = brk.sum(1)
    bits["segpos"] += gamma_bits(nbrk) + nbrk * np.log2(np.maximum(L, 2))
    # atom 1 on +x, atom 2 in xy plane
    q1 = np.round((P[:, 1, 0] - R0) / djump).astype(np.int64)
    D[:, 1, 0] = R0 + q1 * djump; bits["start"] += gamma_bits(q1)
    v = P[:, 2] - D[:, 1]; r2 = np.linalg.norm(v, axis=1)
    a2 = np.arccos(np.clip(-v[:, 0] / np.maximum(r2, 1e-9), -1, 1))   # angle relative to -x (bond direction p1->p0 reversed)
    dA = djump / R0
    qa = np.round(a2 / dA).astype(np.int64); qr = np.round((r2 - R0) / djump).astype(np.int64)
    ah = qa * dA; rh = R0 + qr * djump
    D[:, 2] = D[:, 1] + rh[:, None] * np.stack([-np.cos(ah), np.sin(ah), np.zeros(N)], 1)
    bits["start"] += np.log2(max(math.pi / dA, 2)) + gamma_bits(qr)
    D[L < 3, 2] = P[L < 3, 2]
    for i in range(3, Lm):
        act = np.nonzero(L > i)[0]
        if len(act) == 0:
            break
        a, b, c = D[act, i - 3], D[act, i - 2], D[act, i - 1]
        R = frames(a, b, c)
        x = np.einsum("nji,nj->ni", R, P[act, i] - c)
        isb = brk[act, i]
        nb = ~isb
        newa = np.zeros(len(act)); newp = np.zeros(len(act))
        if isb.any():
            ib = act[isb]
            q = np.round(x[isb] / djump).astype(np.int64)
            xh = q * djump
            D[ib, i] = c[isb] + np.einsum("nij,nj->ni", R[isb], xh)
            bits["brk"][ib] += gamma_bits(q).sum(1)
        if nb.any():
            ia_ = act[nb]
            cell, ir, xh = Q.cands(x[nb])
            c1 = ctx1_of(prev_a[ia_], prev_p[ia_], prev_sp[ia_])
            k2 = model.ctx2(c1, cls2_of(p2[ia_], sp2[ia_]), AAc[ia_, i])
            bt = model.bits[k2[:, None], cell] + model.rbits[ir]
            dist = ((xh - x[nb][:, None]) ** 2).sum(-1)
            j = np.argmin(dist + lam * bt, axis=1)
            rows = np.arange(len(ia_))
            ch = cell[rows, j]; chr_ = ir[rows, j]
            D[ia_, i] = c[nb] + np.einsum("nij,nj->ni", R[nb], xh[rows, j])
            bits["sym"][ia_] += model.bits[k2, ch]; bits["r"][ia_] += model.rbits[chr_]
            al, ph = Q.angles_of_cell(ch)
            newa[nb] = al; newp[nb] = ph
            if collect:
                st["c2"].append(k2); st["cell"].append(ch); st["ir"].append(chr_)
                xx = x[nb]; rr = np.linalg.norm(xx, axis=1)
                st["al"].append(np.arccos(np.clip(xx[:, 0] / np.maximum(rr, 1e-9), -1, 1)))
                st["ph"].append(np.arctan2(xx[:, 2], xx[:, 1]))
        # shift context state
        p2[act] = prev_p[act]; sp2[act] = prev_sp[act]
        prev_a[act] = newa; prev_p[act] = newp; prev_sp[act] = isb
    out = dict(D=D, bits=bits)
    if collect:
        out["stats"] = {k: np.concatenate(v) for k, v in st.items()}
    return out


def subset(packed, idx):
    P, SG, AAc, L, Rs, ts = packed
    return (P[idx], SG[idx], AAc[idx], L[idx], [Rs[i] for i in idx], [ts[i] for i in idx])


class DensityModel(Model):
    """Context model built from a smoothed continuous density p(alpha, phi | context) on a fine grid
    (alpha 1.5 deg x phi 2 deg), integrated over each quantizer cell (3x3 sub-points per cell).
    Smoothing: Gaussian blur (sigma in fine bins) then back-off P2 -> P1 -> P0 with pseudo-counts beta."""
    NA_F, NP_F = 120, 180

    def __init__(self, Q, order=2, aa=False, beta1=20.0, beta2=20.0, sigma=1.5, mix_counts=0.0):
        super().__init__(Q.ncell, Q.nr, order, aa, beta1, beta2)
        self.Q, self.sigma, self.mix_counts = Q, sigma, mix_counts

    def _cell_points(self):
        Q = self.Q
        if isinstance(Q, SphQ):
            ia = np.repeat(np.arange(Q.nA), Q.nphi); ip = np.arange(Q.ncell) - Q.off[ia]
            npf = Q.nphi[ia]
            lo = np.maximum((ia - 0.5) * Q.dA, 0); hi = np.minimum((ia + 0.5) * Q.dA, math.pi)
            area = (np.cos(lo) - np.cos(hi)) * TWO_PI / npf
            fr = np.array([-1 / 3, 0, 1 / 3])
            A = lo[:, None] + (hi - lo)[:, None] * (0.5 + fr[None])        # (ncell,3)
            Pp = (ip * TWO_PI / npf)[:, None] + (TWO_PI / npf)[:, None] * fr[None]
            A = np.repeat(A, 3, 1); Pp = np.tile(Pp, (1, 3))
            return A, Pp, area
        # VQ: Voronoi cells are irregular; use the codeword direction only (area from empirical spread)
        return Q.al[:, None], Q.ph[:, None], None

    def fit_density(self, c2, al, ph, ir, cell=None):
        from scipy.ndimage import gaussian_filter
        NA, NP = self.NA_F, self.NP_F
        fa = np.minimum((al / math.pi * NA).astype(np.int64), NA - 1)
        fp = np.mod(((ph + math.pi) / TWO_PI * NP).astype(np.int64), NP)
        fb = fa * NP + fp
        par = self.parent()

        def hist(ctx, n):
            Hh = np.bincount(ctx * (NA * NP) + fb, minlength=n * NA * NP).reshape(n, NA, NP).astype(np.float32)
            if self.sigma > 0:
                Hh = gaussian_filter(Hh, (0, self.sigma, self.sigma), mode=("nearest", "nearest", "wrap"))
            return Hh
        H0 = hist(np.zeros_like(c2), 1)[0]
        P0 = (H0 + 1e-3 / (NA * NP) * H0.sum()) ; P0 /= P0.sum()
        H1 = hist(par[c2], self.n1)
        P1 = (H1 + self.beta1 * P0[None]) / (H1.sum((1, 2), keepdims=True) + self.beta1)
        del H1
        if self.n2 != self.n1:
            H2 = hist(c2, self.n2)
            P2 = (H2 + self.beta2 * P1[par]) / (H2.sum((1, 2), keepdims=True) + self.beta2)
            del H2
        else:
            P2 = P1
        # density per steradian on the fine grid
        acen = (np.arange(NA) + 0.5) / NA * math.pi
        binarea = (math.pi / NA) * (TWO_PI / NP) * np.sin(acen)
        dens = P2 / binarea[None, :, None]
        A, Pp, area = self._cell_points()
        ga = np.minimum((A / math.pi * NA).astype(np.int64), NA - 1)
        gp = np.mod(((np.mod(Pp + math.pi, TWO_PI)) / TWO_PI * NP).astype(np.int64), NP)
        g = (ga * NP + gp)                                  # (ncell, S)
        dflat = dens.reshape(len(dens), -1)
        bits = np.empty((len(dens), self.ncell), np.float32)
        for s0 in range(0, len(dens), 256):
            pc = dflat[s0:s0 + 256][:, g].mean(-1)         # (b, ncell)
            if area is not None:
                pc = pc * area[None]
            pc = pc / pc.sum(1, keepdims=True)
            bits[s0:s0 + 256] = -np.log2(np.maximum(pc, 1e-12))
        self.bits = bits
        Cr = np.bincount(ir, minlength=self.nr).astype(np.float64)
        self.rbits = (-np.log2((Cr + 0.05) / (Cr.sum() + 0.05 * self.nr))).astype(np.float32)
        return self


def refine_with_counts(m, c2, cell, beta=20.0):
    """ECVQ step: P(cell|ctx) = (count of CHOSEN cells + beta * P_model) / (n_ctx + beta)."""
    Pm = np.exp2(-m.bits.astype(np.float64)) if m.bits.size < 3e7 else np.exp2(-m.bits)
    Cc = np.bincount(c2 * m.ncell + cell, minlength=m.n2 * m.ncell).reshape(m.n2, m.ncell)
    P = (Cc + beta * Pm) / (Cc.sum(1, keepdims=True) + beta)
    m.bits = (-np.log2(np.maximum(P, 1e-12))).astype(np.float32)
    return m


def train(packed_tr, Q, lam, order=2, aa=False, iters=2, beta=(8.0, 8.0), density=False, sigma=1.5):
    m = Model(Q.ncell, Q.nr, order, aa, *beta).uniform()
    e = encode(packed_tr, Q, m, 0.0, collect=True)
    for it in range(iters):
        s = e["stats"]
        if density:
            m = DensityModel(Q, order, aa, *beta, sigma=sigma).fit_density(s["c2"], s["al"], s["ph"], s["ir"])
        else:
            m = Model(Q.ncell, Q.nr, order, aa, *beta).fit(s["c2"], s["cell"], s["ir"])
        if it < iters - 1:
            e = encode(packed_tr, Q, m, lam, collect=True)
    return m


def summarize(packed, enc):
    P, SG, AAc, L, Rs, ts = packed
    mask = np.arange(P.shape[1])[None] < L[:, None]
    d2 = ((enc["D"] - P) ** 2).sum(-1)[mask]
    tot = sum(enc["bits"][k].sum() for k in enc["bits"]); nres = L.sum()
    bm = mask[:, 1:] & (SG[:, 1:] == SG[:, :-1])
    db = ((np.diff(enc["D"], axis=1) - np.diff(P, axis=1)) ** 2).sum(-1)[bm]
    out = {"bond_err_rms": float(np.sqrt(db.mean())), "bpr": float(tot / nres), "rmsd": float(np.sqrt(d2.mean())), "maxdev": float(np.sqrt(d2.max())),
           "p99dev": float(np.sqrt(np.percentile(d2, 99)))}
    for k in enc["bits"]:
        out["bpr_" + k] = float(enc["bits"][k].sum() / nres)
    out["bits_per_entry_nonres"] = float((enc["bits"]["start"].sum() + enc["bits"]["segpos"].sum()) / len(L))
    return out


def decoded_world(packed, enc):
    """Back to the original frame (the rigid motion is NOT stored; this is for measuring only)."""
    P, SG, AAc, L, Rs, ts = packed
    return [enc["D"][k, :L[k]] @ Rs[k] + ts[k] for k in range(len(L))]


def encode_beam(packed, Q, model, lam, B=4, chunk=1500):
    """Trellis / beam-search RDO: keeps the B best partial decodings (by sum |err|^2 + lambda*bits)
    per entry instead of choosing greedily. Same bitstream format as encode()."""
    P_all, SG_all, AAc_all, L_all, _, _ = packed
    Dout = np.zeros_like(P_all)
    bits_out = dict(sym=np.zeros(len(L_all)), r=np.zeros(len(L_all)), start=np.zeros(len(L_all)),
                    brk=np.zeros(len(L_all)), segpos=np.zeros(len(L_all)))
    order = np.argsort(L_all)
    for c0 in range(0, len(order), chunk):
        idx = order[c0:c0 + chunk]
        P, SG, AAc, L = P_all[idx], SG_all[idx], AAc_all[idx], L_all[idx]
        Lm = int(L.max()); P = P[:, :Lm]; SG = SG[:, :Lm]; AAc = AAc[:, :Lm]
        g = encode((P, SG, AAc, L, None, None), Q, model, lam)   # greedy pass: start/brk/segpos bits + atoms 0..2
        n = len(idx)
        D = np.repeat(g["D"][:, None, :3], B, 1)                 # (n,B,3,3) last three atoms per beam
        hist = np.zeros((n, Lm, B, 3), np.float32); back = np.zeros((n, Lm, B), np.int16)
        hist[:, :3] = g["D"][:, :3, None].astype(np.float32)
        J = np.full((n, B), np.inf); J[:, 0] = 0.0
        sym = np.zeros((n, B)); rb = np.zeros((n, B)); brkb = np.zeros((n, B))
        pa = np.zeros((n, B)); pp = np.zeros((n, B)); psp = np.ones((n, B), bool); p2 = np.zeros((n, B)); s2 = np.ones((n, B), bool)
        brk = np.zeros((n, Lm), bool); brk[:, 1:] = (SG[:, 1:] != SG[:, :-1]) & (SG[:, 1:] >= 0)
        for i in range(3, Lm):
            act = np.nonzero(L > i)[0]
            if len(act) == 0:
                break
            na = len(act)
            a = D[act, :, 0].reshape(-1, 3); b = D[act, :, 1].reshape(-1, 3); c = D[act, :, 2].reshape(-1, 3)
            R = frames(a, b, c)
            pt = np.repeat(P[act, i], B, 0)
            x = np.einsum("nji,nj->ni", R, pt - c)
            isb = np.repeat(brk[act, i], B)
            cell, ir, xh = Q.cands(x)
            C_ = cell.shape[1]
            c1 = ctx1_of(pa[act].ravel(), pp[act].ravel(), psp[act].ravel())
            k2 = model.ctx2(c1, cls2_of(p2[act].ravel(), s2[act].ravel()), np.repeat(AAc[act, i], B))
            bt = model.bits[k2[:, None], cell] + model.rbits[ir]
            dist = ((xh - x[:, None]) ** 2).sum(-1)
            if isb.any():   # break: single deterministic jump candidate
                djump = Q.delta
                q = np.round(x[isb] / djump); xh[isb] = (q * djump)[:, None]; dist[isb] = ((q * djump - x[isb]) ** 2).sum(-1)[:, None]
                bt[isb] = gamma_bits(q.astype(np.int64)).sum(1)[:, None]
                bt[isb, 1:] = 1e9; dist[isb, 1:] = 1e9
            Jc = (J[act].reshape(-1, 1) + dist + lam * bt).reshape(na, B * C_)
            sel = np.argpartition(Jc, B - 1, axis=1)[:, :B] if B * C_ > B else np.tile(np.arange(B), (na, 1))
            Jn = np.take_along_axis(Jc, sel, 1)
            pb = sel // C_; pc = sel % C_
            flat = (np.arange(na)[:, None] * B + pb)                    # parent row in the (na*B) arrays
            rows = flat.ravel(); cols = pc.ravel()
            xsel = xh[rows, cols]; Rsel = R[rows]; csel = c[rows]
            newp = csel + np.einsum("nij,nj->ni", Rsel, xsel)
            bsel = bt[rows, cols]; isbs = isb[rows]
            ch = cell[rows, cols]
            al, ph = Q.angles_of_cell(ch)
            al = np.where(isbs, 0.0, al); ph = np.where(isbs, 0.0, ph)
            rbits_sel = np.where(isbs, 0.0, model.rbits[ir[rows, cols]])
            # update state (gather parents)
            Dp = D[act].reshape(-1, 3, 3)[rows]
            Dn = np.stack([Dp[:, 1], Dp[:, 2], newp], 1).reshape(na, B, 3, 3)
            symn = sym[act].ravel()[rows] + np.where(isbs, 0.0, bsel - rbits_sel)
            rbn = rb[act].ravel()[rows] + rbits_sel
            brkn = brkb[act].ravel()[rows] + np.where(isbs, bsel, 0.0)
            p2n = pp[act].ravel()[rows]; s2n = psp[act].ravel()[rows]
            D[act] = Dn; J[act] = Jn
            sym[act] = symn.reshape(na, B); rb[act] = rbn.reshape(na, B); brkb[act] = brkn.reshape(na, B)
            p2[act] = p2n.reshape(na, B); s2[act] = s2n.reshape(na, B)
            pa[act] = al.reshape(na, B); pp[act] = ph.reshape(na, B); psp[act] = isbs.reshape(na, B)
            hist[act, i] = newp.reshape(na, B, 3); back[act, i] = pb
        best = np.argmin(J, 1)
        Dc = np.zeros((n, Lm, 3))
        for k in range(n):
            bb = best[k]
            for i in range(L[k] - 1, 2, -1):
                Dc[k, i] = hist[k, i, bb]; bb = back[k, i, bb]
            Dc[k, :3] = g["D"][k, :3]
        Dout[idx, :Lm] = Dc
        r_ = np.arange(n)
        bits_out["sym"][idx] = sym[r_, best]; bits_out["r"][idx] = rb[r_, best]
        bits_out["brk"][idx] = brkb[r_, best]
        bits_out["start"][idx] = g["bits"]["start"]; bits_out["segpos"][idx] = g["bits"]["segpos"]
    return dict(D=Dout, bits=bits_out)
