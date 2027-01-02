"""Does the learned code find relatives better than 3Di? Queries: SCOPe40 domains of the VALIDATION folds (development half, not used for training). Database: all SCOPe40 domains + 100,000 AFDB cluster representatives.
First stage = best ungapped local diagonal segment, for: 3Di (log-odds matrix estimated on the training pairs, same estimator), 3Di + amino acid (two matrices added), the learned code as floating point vectors, and as 256 letters (k-means of the target vectors; the query keeps its vectors).
Ranking by score / sqrt(max length). Recall of family, superfamily (other family) and fold (other superfamily) members in the first 100 and 1,000. mix = also sums with 3Di and amino acid weights.
usage: l3_eval.py CODE.pt [NQ] [mix]"""
import sys, time, collections, numpy as np, torch, torch.nn.functional as F
sys.argv, av = sys.argv[:1], sys.argv[1:]; import l2_train as T
NQ = int(av[1]) if len(av) > 1 else 200; ck = torch.load(av[0]); net = T.Code(**ck["cfg"]).cuda().eval(); net.load_state_dict(ck["w"]); S = T.load("scope.npz"); A = T.load("afdb.npz"); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); tau = float(net.t.exp()); vs = set(); sc = []
pairs = [l.rstrip("\n").split("\t") for l in open(T.D + "pairs.tsv")]; val = sorted({p[1] for p in pairs if p[0] == "val"} | {p[2] for p in pairs if p[0] == "val"}); nid = {n: i for i, n in enumerate(S["names"])}
def embed(Z, noise):
    n = np.diff(Z["off"]); o = np.argsort(n, kind="stable"); E = torch.zeros(int(Z["off"][-1]), net.cfg["dim"], dtype=torch.float16, device="cuda"); i = 0
    with torch.no_grad():
        while i < len(o):
            b = max(1, min(256, int(6e6 // max(64, n[o[min(len(o) - 1, i + 255)]]) ** 2))); ids = o[i:i + b]; i += b; x, a, s, L = T.batch(Z, ids, noise)
            if L.max() > 2000: x, a, s, L = x[:, :2000], a[:, :2000], s[:, :2000], L.clamp(max=2000)
            with torch.autocast("cuda", torch.float16): e, m = net(x, a, s, L)
            for j, k in enumerate(ids): l = int(L[j]); E[int(Z["off"][k]):int(Z["off"][k]) + l] = e[j, :l].half()
    return E
t0 = time.time(); ES = embed(S, .13); EQ = embed(S, 0.); EA = embed(A, 0.); print("embedding %.0f s for %.1f M residues" % (time.time() - t0, (len(ES) + len(EA)) / 1e6), flush=True)
aa = torch.from_numpy(np.concatenate([S["aa"], A["aa"]])).cuda().long(); ss = torch.from_numpy(np.concatenate([S["ss"], A["ss"]])).cuda().long(); off = np.concatenate([S["off"], A["off"][1:] + S["off"][-1]]); Lt = torch.from_numpy(np.diff(off)).cuda(); nS = len(S["names"]); G = torch.cat([ES, EA]); own = torch.repeat_interleave(torch.arange(len(Lt), device="cuda"), Lt)
M3 = np.ones((21, 21)); MA = np.ones((21, 21)); I, J = [], []; r = np.random.default_rng(0)   # matrices and the constant of the learned score from the training pairs
for p in (p for p in pairs if p[0] == "train" and max(float(p[4]), float(p[5])) >= .5):
    i, j = T.cig(p[8], int(p[6]) - 1, int(p[7]) - 1); i = i + S["off"][nid[p[1]]]; j = j + S["off"][nid[p[2]]]; np.add.at(M3, (S["ss"][i], S["ss"][j]), 1); np.add.at(MA, (S["aa"][i], S["aa"][j]), 1); I.append(i); J.append(j)
def lo(M): M = (M + M.T)[:20, :20]; M /= M.sum(); b = M.sum(0); R = np.zeros((21, 21), np.float32); R[:20, :20] = np.log(M / b[:, None] / b); return torch.from_numpy(R).cuda(), (M * R[:20, :20]).sum()
M3, i3 = lo(M3); MA, ia = lo(MA); w = r.permutation(sum(map(len, I)))[:200000]; I = np.concatenate(I)[w]; J = np.concatenate(J)[w]; bg = G[torch.randint(len(ES), len(G), (20000,), device="cuda")].float()
with torch.no_grad(): lz = torch.cat([torch.logsumexp(EQ[x].float() @ bg.T * tau, 1) - np.log(len(bg)) for x in torch.from_numpy(I[:50000]).cuda().split(5000)]); Z0 = lz.mean(); pmi = ((EQ[torch.from_numpy(I[:50000]).cuda()].float() * ES[torch.from_numpy(J[:50000]).cuda()].float()).sum(1) * tau - lz).mean()
print("information per aligned training residue pair: 3Di %.2f, amino acid %.2f, learned %.2f nats" % (i3, ia, pmi), flush=True)
X = G[torch.randint(0, len(G), (400000,), device="cuda")].float(); C = X[:256].clone()
for _ in range(25): a = (X @ C.T).argmax(1); C = F.normalize(torch.zeros_like(C).index_add_(0, a, X) + 1e-6 * C, dim=1)
code = torch.cat([(g.float() @ C.T).argmax(1) for g in G.split(2000000)]); print("letters used", len(code.unique()), "entropy %.2f bits" % (-(p := torch.bincount(code, minlength=256).double() / len(code)) * torch.log2(p.clamp(min=1e-12))).sum())
def diag(prof, idx):   # prof [Lq, K] scores for letter k (or callable giving column scores), best ungapped segment per target: running maximum along diagonals
    Lq = prof.shape[0]; h = torch.zeros(len(idx) + 1, device="cuda"); best = torch.zeros(len(idx), device="cuda"); st = torch.ones(len(idx), device="cuda"); st[torch.from_numpy(off[:-1]).cuda()] = 0
    for i in range(Lq): h_ = h[:-1] * st; n = (h_ + (prof[i][idx] if idx.dtype == torch.long else idx_score(prof[i], idx))).clamp_(min=0); torch.maximum(best, n, out=best); h = F.pad(n, (1, 0))
    return torch.zeros(len(Lt), device="cuda").scatter_reduce_(0, own, best, "amax")
def idx_score(q, E): return (E @ q.to(E.dtype)).float()
pick = r.permutation(len(val))[:NQ]; res = collections.defaultdict(list); lev = lambda c, k: c.rsplit(".", k)[0]; names = S["names"]; cl = np.array([lab[n] for n in names]); c1 = np.array([lev(c, 1) for c in cl]); c2 = np.array([lev(c, 2) for c in cl]); comb = ss * 21 + aa
SHIFT = (0.,); cj = code * 21 + aa; cs = code * 21 + ss
with torch.no_grad():
    for z, k in enumerate(pick):
        q = nid[val[k]]; o = slice(int(S["off"][q]), int(S["off"][q + 1])); e = EQ[o].float(); lzq = torch.logsumexp(e @ bg.T * tau, 1) - np.log(len(bg)); Lq = len(e); P = {"3Di": (M3[ss[o]], ss)}
        P["3Di+aa"] = ((M3[ss[o]][:, :, None] + MA[aa[o]][:, None, :]).reshape(Lq, -1), comb)
        for sh in SHIFT: P[f"learned letters -{sh}"] = (e @ C.T * tau - lzq[:, None] - sh, code)
        LP = e @ C.T * tau - lzq[:, None]
        for w in (.5, 1.): P[f"learned + {w} aa"] = ((w * MA[aa[o]][:, None, :] + LP[:, :, None]).reshape(Lq, -1), cj)
        if "mix" in av:
            for u, v_ in ((.5, .5), (1., .5), (1., 1.), (1.5, 1.), (2., 1.), (2., 2.)): P[f"learned + {u} 3Di + {v_} aa"] = ((u * M3[ss[o]][:, None, :, None] + v_ * MA[aa[o]][:, None, None, :] + LP[:, :, None, None]).reshape(Lq, -1), cs * 21 + aa)
        P["learned + 3Di"] = ((M3[ss[o]][:, None, :] + LP[:, :, None]).reshape(Lq, -1), cs)
        T_ = [np.flatnonzero((cl == cl[q]) & (names != names[q])), np.flatnonzero((c1 == c1[q]) & (cl != cl[q])), np.flatnonzero((c2 == c2[q]) & (c1 != c1[q]))]
        for n, (p, ix) in P.items():
            s = diag(p.float(), ix) / torch.sqrt(torch.clamp(Lt, min=Lq).float()); s[q] = -1; top = s.topk(1000).indices.cpu().numpy(); res[n].append([len(np.intersect1d(top[:c], t)) / len(t) if len(t) else np.nan for c in (100, 1000) for t in T_])
for n, v in res.items(): m = np.nanmean(v, 0); print(f"{n:24s} @100 family {m[0]:.3f} superfamily {m[1]:.3f} fold {m[2]:.3f} | @1000 family {m[3]:.3f} superfamily {m[4]:.3f} fold {m[5]:.3f}")
print("%.0f s" % (time.time() - t0))
