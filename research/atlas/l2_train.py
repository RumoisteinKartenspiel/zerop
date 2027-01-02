"""A learned residue code for searching and aligning structures. Input per residue: amino acid, 3Di letter, local C-alpha geometry and the 16 nearest residues in the local frame (all available from the 1.56 B/residue database).
Trained on pairs of residues that TM-align puts on each other (training folds of l0_pairs.py); loss: softmax over all residues of the batch (so the score tends to log p(i,j) / p(i) p(j)).
Target side gets the error of the coarse trace (0.23 A). Options: af = mix in the AFDB pairs of l4_afdb_pairs.py (3 of 4 batches); noaa / no3di = without that input.
h=, dim= network and code size; mix= share of AFDB batches.
usage: l2_train.py OUT STEPS [af] [noaa] [no3di] [h=N] [dim=N] [mix=F]"""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
D = "/dev/shm/zerop_master/dev/l0/"; dev = "cuda"
def take(t, idx):   # t [B, N, K], idx [B, N, J] -> [B, N, J, K]
    B, N, K = t.shape; return t.reshape(B * N, K)[(idx + N * torch.arange(B, device=t.device)[:, None, None]).reshape(-1)].reshape(*idx.shape, K)
def geom(x, L):   # x [B, N, 3], L lengths -> per residue features and neighbour features; rotation invariant, handed
    B, N, _ = x.shape; m = torch.arange(N, device=x.device)[None] < L[:, None]; at = lambda k: x[:, (torch.arange(N, device=x.device) + k).clamp(0, N - 1)]; ok = lambda k: m & ((torch.arange(N, device=x.device) + k >= 0)[None]) & (torch.arange(N, device=x.device)[None] + k < L[:, None])
    u = F.normalize(at(1) - x, dim=-1); v = F.normalize(x - at(-1), dim=-1); e1 = F.normalize(u + v, dim=-1); e2 = F.normalize(u - v, dim=-1); e3 = torch.cross(e1, e2, dim=-1); R = torch.stack([e1, e2, e3], -1)   # frame of residue i
    loc = []
    for k in (-8, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8):
        w = ok(k).float()[..., None]; d = at(k) - x; loc.append(torch.einsum("bnd,bndk->bnk", d, R) / 10 * w); loc.append(torch.exp(-d.norm(dim=-1, keepdim=True) / 8) * w)
    with torch.no_grad():
        dist = torch.cdist(x, x); far = (torch.arange(N, device=x.device)[None] - torch.arange(N, device=x.device)[:, None]).abs() < 4; dist = dist.masked_fill(far[None] | ~m[:, None], 1e4); dn, idx = dist.topk(min(16, N), largest=False)
    nx = take(x, idx)
    rel = nx - x[:, :, None]; lr = torch.einsum("bnjd,bndk->bnjk", rel, R); d = rel.norm(dim=-1, keepdim=True); nu = take(u, idx); lu = torch.einsum("bnjd,bndk->bnjk", nu, R)
    sep = (idx - torch.arange(N, device=x.device)[None, :, None]).float()[..., None]; g = torch.cat([lr / d.clamp(min=1), torch.exp(-((d - torch.linspace(4, 18, 8, device=x.device)) / 2) ** 2), lu, torch.sign(sep), torch.log1p(sep.abs()) / 5], -1); return torch.cat(loc, -1), g, idx, (dn < 20), m
class Code(nn.Module):
    def __init__(s, dim=32, h=192, aa=True, tdi=True):
        super().__init__(); s.cfg = dict(dim=dim, h=h, aa=aa, tdi=tdi); s.ea = nn.Embedding(22, 24); s.es = nn.Embedding(22, 24); s.loc = nn.Linear(56, h); s.seq = nn.Linear(48, h)
        s.n1 = nn.Sequential(nn.Linear(16 + 48, h), nn.GELU(), nn.Linear(h, h)); s.c = nn.ModuleList([nn.Conv1d(h, h, 5, padding=2 * k, dilation=k) for k in (1, 2)]); s.ln = nn.ModuleList([nn.LayerNorm(h) for _ in range(4)]); s.f = nn.ModuleList([nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Linear(2 * h, h)) for _ in range(2)]); s.out = nn.Linear(h, dim); s.t = nn.Parameter(torch.tensor(2.0))
    def forward(s, x, aa, ss, L):
        if not s.cfg["aa"]: aa = torch.full_like(aa, 20)
        if not s.cfg["tdi"]: ss = torch.full_like(ss, 20)
        loc, g, idx, near, m = geom(x, L); q = torch.cat([s.ea(aa), s.es(ss)], -1); nq = take(q, idx); n = (s.n1(torch.cat([g, nq], -1)) * near[..., None]).sum(2) / 8; h = s.loc(loc) + s.seq(q) + n
        for c, l, f, l2 in zip(s.c, s.ln[:2], s.f, s.ln[2:]): h = h + F.gelu(c((l(h) * m[..., None]).transpose(1, 2))).transpose(1, 2); h = h + f(l2(h))
        return F.normalize(s.out(h), dim=-1) * m[..., None], m
def load(f): z = np.load(D + f); return {k: z[k] for k in z.files}
def batch(S, ids, noise=0.):
    L = np.array([S["off"][i + 1] - S["off"][i] for i in ids]); N = L.max(); x = np.zeros((len(ids), N, 3), np.float32); a = np.full((len(ids), N), 21, np.int64); s = a.copy()
    for j, i in enumerate(ids): o = slice(S["off"][i], S["off"][i + 1]); x[j, :L[j]] = S["xyz"][o] - S["xyz"][o].mean(0); a[j, :L[j]] = S["aa"][o]; s[j, :L[j]] = S["ss"][o]
    x = torch.from_numpy(x).to(dev); x = x + noise * torch.randn_like(x) if noise else x; return x, torch.from_numpy(a).to(dev), torch.from_numpy(s).to(dev), torch.from_numpy(L).to(dev)
def cig(c, i, j):
    I, J, n = [], [], 0
    for z in c:
        if z.isdigit(): n = 10 * n + int(z); continue
        if z == "M": I.append(np.arange(i, i + n)); J.append(np.arange(j, j + n)); i += n; j += n
        elif z == "I": i += n
        elif z == "D": j += n
        n = 0
    return np.concatenate(I), np.concatenate(J)
if __name__ == "__main__":
    out, steps = sys.argv[1], int(sys.argv[2]); S = load("scope.npz"); nid = {n: i for i, n in enumerate(S["names"])}; torch.manual_seed(1); rng = np.random.default_rng(1); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); by = {"train": {}, "val": {}}
    for l in open(D + "pairs.tsv"):
        sp, q, t, fam, a, b, qs, ts, c = l.rstrip("\n").split("\t")
        if max(float(a), float(b)) < .5 or min(float(a), float(b)) < .35: continue
        by[sp].setdefault(lab[q].rsplit(".", 1)[0], []).append((nid[q], nid[t], *cig(c, int(qs) - 1, int(ts) - 1)))
    af = None
    if "af" in sys.argv:
        import glob; af = [l.rstrip("\n").split("\t") for f in sorted(glob.glob(D + "afpairs.*.tsv")) for l in open(f)]; af = [p for p in af if min(float(p[3]), float(p[4])) >= .45]; Z = np.load(D + "af.npz"); Z = {k: Z[k] for k in Z.files}; aid = {n: i for i, n in enumerate(Z["names"])}; print("AFDB pairs", len(af), "identity quartiles", np.percentile([float(p[2]) for p in af], [25, 50, 75]), flush=True)
    print({k: (len(v), sum(map(len, v.values()))) for k, v in by.items()}, flush=True); xy = S["xyz"]; off = S["off"]
    opt_ = dict(a.split("=") for a in sys.argv[3:] if "=" in a); net = Code(dim=int(opt_.get("dim", 32)), h=int(opt_.get("h", 192)), aa="noaa" not in sys.argv, tdi="no3di" not in sys.argv).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps); fams = {k: sorted(v) for k, v in by.items()}
    def hide(b, train):   # a tenth of the proteins lose their amino acids, a tenth their 3Di letters, and 5 % of all letters are unknown
        if not train: return b
        x, a, s, L = b; n = len(a); u = torch.rand(n, 1, device=dev); w = torch.rand(a.shape, device=dev); z = torch.rand(a.shape, device=dev); return x, torch.where((a < 21) & ((u < .1) | (w < .05)), 20, a), torch.where((s < 21) & ((u > .9) | (z < .05)), 20, s), L
    def draw_af():
        P = []
        while len(P) < 64:
            p = af[rng.integers(len(af))]
            if p[0] in aid and p[1] in aid: P.append((aid[p[0]], aid[p[1]], *cig(p[7], int(p[5]) - 1, int(p[6]) - 1)))
        return P
    def step(sp, train):
        if train and af is not None and rng.random() < float(opt_.get("mix", .75)): P = draw_af(); U = Z
        else: P = None; U = S
        off = U["off"]
        if P is None: sf = rng.choice(len(fams[sp]), min(48, len(fams[sp])), replace=False); P = [by[sp][fams[sp][i]][rng.integers(len(by[sp][fams[sp][i]]))] for i in sf]
        P = [p for p in P if max(off[p[0] + 1] - off[p[0]], off[p[1] + 1] - off[p[1]]) <= 500]
        if not P: return None
        if rng.random() < .5: P = [(p[1], p[0], p[3], p[2]) for p in P]
        E, _ = net(*hide(batch(U, [p[0] for p in P], .05 if train else 0), train)); G, _ = net(*hide(batch(U, [p[1] for p in P], .13), train)); I, J, B = [], [], []
        for k, p in enumerate(P): w = rng.permutation(len(p[2]))[:40]; I.append(p[2][w]); J.append(p[3][w]); B += [k] * len(w)
        B = torch.tensor(B, device=dev); I = torch.from_numpy(np.concatenate(I)).to(dev); J = torch.from_numpy(np.concatenate(J)).to(dev); e, g = E[B, I], G[B, J]; s = e @ g.T * net.t.exp(); same = (B[:, None] == B[None]) & ~torch.eye(len(B), dtype=torch.bool, device=dev); near = same & ((J[:, None] - J[None]).abs() < 3); s = s.masked_fill(near, -1e4); y = torch.arange(len(B), device=dev)
        return (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2, (s.argmax(1) == y).float().mean(), np.log(len(B))
    t0 = time.time()
    for i in range(steps):
        r = step("train", True)
        if r is None: continue
        opt.zero_grad(); r[0].backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if i % 250 == 249 or i == steps - 1:
            net.eval()
            with torch.no_grad(): v = [[float(z) for z in step("val", False)] for _ in range(30)]
            net.train(); v = np.mean(v, 0); print(f"step {i + 1} {time.time() - t0:.0f} s train {r[0].item():.3f} val {v[0]:.3f} information {v[2] - v[0]:.3f} nats, top-1 {v[1]:.3f}", flush=True); torch.save({"cfg": net.cfg, "w": net.state_dict()}, out)
