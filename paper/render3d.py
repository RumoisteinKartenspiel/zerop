"""Shaded protein ribbons from C-alpha coordinates, numpy only. Helices and strands are found from C-alpha distances (P-SEA criteria, simplified);
a ribbon is drawn by splatting small spheres into a depth buffer, then shading by normal, depth and edges. Used for the structure panels of the figures."""
import numpy as np
from matplotlib.colors import to_rgb


def secondary(ca):
    """'H', 'E' or 'C' per residue from distances i,i+2 / i,i+3 / i,i+4."""
    n = len(ca); s = np.array(["C"] * n); d = lambda k: np.linalg.norm(ca[k:] - ca[:-k], axis=1) if n > k else np.zeros(0)
    d2, d3, d4 = d(2), d(3), d(4)
    for i in range(n - 4):
        if abs(d2[i] - 5.5) < .6 and abs(d3[i] - 5.3) < .8 and abs(d4[i] - 6.4) < .9: s[i:i + 5] = "H"
    for i in range(n - 4):
        if (s[i:i + 5] != "H").all() and abs(d2[i] - 6.7) < .7 and abs(d3[i] - 9.9) < 1.0 and abs(d4[i] - 12.4) < 1.5: s[i:i + 4] = "E"
    return s


def kabsch(a, b, w=None):
    """rotation R and shift t with a @ R + t close to b"""
    w = np.ones(len(a)) if w is None else w; w = w / w.sum(); ma, mb = w @ a, w @ b; u, _, vt = np.linalg.svd((a - ma).T @ ((b - mb) * w[:, None]))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]); r = u @ d @ vt; return r, mb - ma @ r


def view(ca):
    """rotation that puts the two longest axes of the structure in the image plane"""
    _, _, v = np.linalg.svd(ca - ca.mean(0), full_matrices=False)
    return (v if np.linalg.det(v) > 0 else v * [[1], [1], [-1]]).T


def spline(p, k):
    """Catmull-Rom, k samples per residue"""
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); t = np.arange(k)[:, None] / k; out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out + [p[-1:]])


def ribbon(ca, ss=None, k=30, coil=.32, helix=1.45, strand=1.25, plain=None):
    """sample points, radii and residue index of one chain. plain: radius of a tube without secondary structure"""
    ca = np.asarray(ca, float); n = len(ca); ss = secondary(ca) if ss is None else ss
    cut = [0] + [i + 1 for i in range(n - 1) if np.linalg.norm(ca[i + 1] - ca[i]) > 5] + [n]; P, R, I = [], [], []
    for a, b in zip(cut, cut[1:]):
        if b - a < 4: continue
        x = ca[a:b].copy(); s = ss[a:b]
        y = x.copy()   # strands are pleated: average the trace there
        for i in range(1, len(x) - 1):
            if s[i] == "E": y[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) / 4
        p = spline(y, k); idx = np.minimum(np.arange(len(p)) / k, len(x) - 1)
        if plain: P.append(p); R.append(np.full(len(p), plain)); I.append(a + np.round(idx)); continue
        v = np.zeros_like(x); v[1:-1] = np.cross(x[1:-1] - x[:-2], x[2:] - x[1:-1]); v[0], v[-1] = v[1], v[-2]; v /= np.linalg.norm(v, axis=1)[:, None] + 1e-9
        for i in range(1, len(v)):
            if v[i] @ v[i - 1] < 0: v[i] = -v[i]
        v = np.array([v[max(0, i - 1):i + 2].mean(0) for i in range(len(v))]); w = np.where(s == "H", helix, np.where(s == "E", strand, 0.))
        for i in range(len(s) - 1):   # arrow heads
            if s[i] == "E" and s[i + 1] != "E": w[i - 1 if i else 0] = 2.1; w[i] = .4
        W = np.interp(idx, np.arange(len(w)), w); Vv = np.stack([np.interp(idx, np.arange(len(w)), v[:, j]) for j in range(3)], 1); Vv /= np.linalg.norm(Vv, axis=1)[:, None] + 1e-9
        for f in np.linspace(-1, 1, 31):
            m = (W > .05) | (f == 0) | (abs(f) < .01); P.append((p + Vv * (W * f)[:, None])[m]); R.append(np.full(m.sum(), coil)[:] * np.where(W[m] > .3, .8, 1)); I.append((a + np.round(idx))[m])
    return np.vstack(P), np.concatenate(R), np.concatenate(I).astype(int)


def draw(chains, size=(700, 700), scale=None, fog=.55, edge=True, pad=3, center=None):
    """chains: list of (points, radii, colours per point (n, 3)). Returns an RGBA image; white paper background is transparent."""
    Wd, Ht = size; A = np.vstack([c[0] for c in chains]); lo, hi = A.min(0) - pad, A.max(0) + pad; c = (lo + hi) / 2 if center is None else np.asarray(center)
    sc = scale or min(Wd / (hi[0] - lo[0]), Ht / (hi[1] - lo[1])); Z = np.full((Ht, Wd), -1e9); N = np.zeros((Ht, Wd, 3)); C = np.ones((Ht, Wd, 3)); G = np.full((Ht, Wd), -1)
    for g, (p, r, col) in enumerate(chains):
        x = (p[:, 0] - c[0]) * sc + Wd / 2; y = Ht / 2 - (p[:, 1] - c[1]) * sc; rp = r * sc
        for q in np.unique(np.round(rp, 2)):
            m = np.ceil(q).astype(int); yy, xx = np.mgrid[-m:m + 1, -m:m + 1]; on = xx ** 2 + yy ** 2 <= q * q; dx, dy = xx[on], yy[on]; h = np.sqrt(np.maximum(q * q - dx ** 2 - dy ** 2, 0)); nn = np.stack([dx, -dy, h], 1) / q
            I = np.flatnonzero(np.round(rp, 2) == q)
            for k in range(0, len(I), 4000):   # the nearest sphere wins each pixel
                i = I[k:k + 4000]; u = x[i].astype(int)[:, None] + dx; v = y[i].astype(int)[:, None] + dy; z = p[i, 2][:, None] + h / sc; w = np.broadcast_to(np.arange(len(dx)), u.shape); j = np.broadcast_to(i[:, None], u.shape)
                ok = (u >= 0) & (u < Wd) & (v >= 0) & (v < Ht); u, v, z, w, j = u[ok], v[ok], z[ok], w[ok], j[ok]; np.maximum.at(Z, (v, u), z); b = z == Z[v, u]
                u, v = u[b], v[b]; N[v, u] = nn[w[b]]; C[v, u] = col[j[b]]; G[v, u] = g
    on = Z > -1e8; z = Z.copy(); z0, z1 = Z[on].min(), Z[on].max(); dz = (Z - z0) / max(z1 - z0, 1e-6)
    # smoother normals from the depth map, mixed with the sphere normals
    zz = np.where(on, Z, z0); gy, gx = np.gradient(zz * sc); D = np.stack([-gx, gy, np.ones_like(gx)], 2); D /= np.linalg.norm(D, axis=2)[..., None]; flat = np.abs(gx) + np.abs(gy) < 3
    M = np.where(flat[..., None], .35 * N + .65 * D, N); M /= np.linalg.norm(M, axis=2)[..., None] + 1e-9; L = np.array([-.45, .55, .70]); L /= np.linalg.norm(L)
    dif = np.clip(M @ L, 0, 1); spec = np.clip(M @ ((L + [0, 0, 1]) / np.linalg.norm(L + [0, 0, 1])), 0, 1) ** 30; I = C * (.45 + .62 * dif)[..., None] + .22 * spec[..., None]
    I = I * (1 - fog * (1 - dz))[..., None] + fog * (1 - dz)[..., None]
    if edge:
        e = np.zeros((Ht, Wd), bool)
        for ax in (0, 1):
            for s in (1, -1): e |= (Z - np.roll(Z, s, ax) > 1.6)
        e &= on; I[e] = I[e] * .35
    return np.dstack([np.clip(I, 0, 1), on.astype(float)])


def downsample(im, f=2):
    """box filter with premultiplied alpha"""
    h, w = im.shape[0] // f * f, im.shape[1] // f * f; a = im[:h, :w, 3:]; p = (im[:h, :w, :3] * a).reshape(h // f, f, w // f, f, 3).mean((1, 3)); a = a.reshape(h // f, f, w // f, f, 1).mean((1, 3)); return np.dstack([np.where(a > 0, p / np.maximum(a, 1e-9), 1), a])


def solid(col, n): return np.tile(to_rgb(col), (n, 1))


def read_pdb_ca(path):
    x, s, seen = [], [], set(); T = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
    for l in open(path):
        if l[:6] in ("ATOM  ", "HETATM") and l[12:16] == " CA " and l[16] in " A" and l[21:27] not in seen: seen.add(l[21:27]); x.append([float(l[30:38]), float(l[38:46]), float(l[46:54])]); s.append(T.get(l[17:20], "X"))
    return np.array(x), "".join(s)
