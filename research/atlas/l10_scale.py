"""7.5 M structures, DEVELOPMENT queries (val.names: 487 domains of folds that the letters were not trained on; QNAMES=q.names: the 300 of d1_scan_norm.py, of which 252 are from training folds): recall of family, superfamily (other family) and fold (other superfamily) members after the scan in learned letters.
usage: l10_scale.py pair                          3Di * 21 + amino acid per residue -> big/pair.u16
       l10_scale.py prof CODE.pt W3DI WAA OUT     query profiles (scale 4 per nat) for lscan2, W3DI = WAA = 0: learned letters only; WL=0 in the environment: without learned letters
       l10_scale.py eval OUT [OUT ...]            lscan2 output (10,000 per query), and the same with other result files"""
import sys, os, numpy as np
AV = sys.argv[1:]; sys.argv = sys.argv[:1]; D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; F = "/home/noahh/frontier_testbed/ram_backup/zerop_master/fs_scale/m_all"; lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); QN = [l.strip().replace(".pdb", "") for l in open(D + os.environ.get("QNAMES", "val.names"))]
if AV[0] == "pair":
    lut = np.full(256, 20, np.uint8)
    for s in (b"ACDEFGHIKLMNPQRSTVWY", b"acdefghiklmnpqrstvwy"): lut[np.frombuffer(s, np.uint8)] = np.arange(20)
    I, J = np.load(B + "ix.npy"), np.load(B + "ix_ss.npy"); n = I[:, 2] - 2; off = np.r_[0, np.cumsum(n)]; a, s = np.memmap(F, np.uint8, "r"), np.memmap(F + "_ss", np.uint8, "r"); o = open(B + "pair.u16", "wb")
    for z in range(0, len(n), 200000):
        e = min(len(n), z + 200000); w = np.arange(off[e] - off[z]) - np.repeat(off[z:e] - off[z], n[z:e]); o.write((lut[s[np.repeat(J[z:e, 1], n[z:e]) + w]].astype("<u2") * 21 + lut[a[np.repeat(I[z:e, 1], n[z:e]) + w]]).tobytes())
    o.close(); assert os.path.getsize(B + "pair.u16") == 2 * off[-1]; print("pair letters", off[-1])
elif AV[0] == "prof":
    ck, w3, wa, out = AV[1], float(AV[2]), float(AV[3]), AV[4]; sys.argv += [ck, "x"]; import torch, l2_train as T, l8_encode as E
    net = E.net_(); C = torch.from_numpy(np.load(ck.replace(".pt", ".cent.npy"))).cuda(); S = T.load("scope.npz"); A = T.load("afdb.npz"); so = S["off"].astype(np.int64); nid = {n: i for i, n in enumerate(S["names"])}; tau = net.t.exp().item()
    m = 30000; e = int(A["off"][m]); G = E.encode(net, A["xyz"][:e].astype(np.float32), A["aa"][:e], A["ss"][:e], A["off"][:m + 1].astype(np.int64), None); torch.manual_seed(0); bg = G[torch.randint(len(G), (20000,), device="cuda")].float()
    EQ = E.encode(net, S["xyz"].astype(np.float32), S["aa"], S["ss"], so, None, 0.); M3, MA = (np.ones((21, 21)) for _ in range(2)); cut = np.cumsum
    for l in open(T.D + "pairs.tsv"):
        p = l.rstrip("\n").split("\t")
        if p[0] != "train" or max(float(p[4]), float(p[5])) < .5: continue
        i, j = T.cig(p[8], int(p[6]) - 1, int(p[7]) - 1); i = i + so[nid[p[1]]]; j = j + so[nid[p[2]]]; np.add.at(M3, (S["ss"][i], S["ss"][j]), 1); np.add.at(MA, (S["aa"][i], S["aa"][j]), 1)
    def lo(M): M = (M + M.T)[:20, :20]; M /= M.sum(); b = M.sum(0); R = np.zeros((21, 21)); R[:20, :20] = np.log(M / b[:, None] / b); return R
    if os.environ.get("SRC"): S = T.load(os.environ["SRC"]); so = S["off"].astype(np.int64); nid = {n: i for i, n in enumerate(S["names"])}; EQ = E.encode(net, S["xyz"].astype(np.float32), S["aa"], S["ss"], so, None, 0.)   # queries from another set; matrices still from the SCOPe training folds
    M3, MA = lo(M3), lo(MA); two = int(w3 > 0 or wa > 0); f = open(out, "wb"); np.array([len(QN), two], "<i4").tofile(f); hi = 0
    for q in QN:
        o = slice(so[nid[q]], so[nid[q] + 1]); x = EQ[torch.arange(o.start, o.stop, device="cuda")].float(); lz = torch.logsumexp(x @ bg.T * tau, 1) - np.log(len(bg)); P = ((x @ C.T * tau - lz[:, None]) * 4 * float(os.environ.get("WL", 1))).round().clamp(-127, 127).T.cpu().numpy(); hi = max(hi, P.max()); np.int32(len(x)).tofile(f); P.astype("i1").tofile(f)
        if two: V = 4 * (w3 * M3[:, None, S["ss"][o]] + wa * MA[None, :, S["aa"][o]]).reshape(441, -1); np.rint(V).clip(-127, 127).astype("i1").tofile(f)
    f.close(); print("queries", len(QN), "tau %.1f" % tau, "largest profile value", hi)
else:
    row = {int(k): i for i, k in enumerate(np.load(B + "db.keys.npy"))} if not os.path.exists(B + "rows.npy") else None
    if row is not None: N = [(row[int(l.split("\t")[0])], l.split("\t")[1].replace(".pdb", "")) for l in open(F + ".lookup") if l.split("\t")[1][:3] != "AF-"]; N = [x for x in N if x[1] in lab]; np.save(B + "rows.npy", np.array(N, dtype=object))
    N = {int(i): n for i, n in np.load(B + "rows.npy", allow_pickle=True)}; al = {n: lab[n] for n in N.values()}; lev = lambda c, i: c.rsplit(".", i)[0]; cuts = (100, 1000, 3000, 10000); print("SCOPe domains in the database", len(al)); H = {}
    for f in AV[1:]:
        R = []
        if f.startswith("v2:"):   # v2:on_10000 = zerop's SCOPe and AFDB lists of v2_dev.sh merged by score
            Hq = {q: [] for q in QN}; V = D + "v2/"
            for d in (("scope", "afdb") if f[3] == "o" else ("joint",)):   # v2:dev_10000 = one joint database (the fair comparison)
                for l in open(f"{V}{d}_{f[3:]}.tsv"):
                    p = l.rstrip("\n").split("\t"); Hq[p[0].replace(".pdb", "")].append((-float(p[2]), p[1].replace(".pdb", "") if d != "afdb" else None)) if p[0] != "query" else None
            L_ = [[n if n in al else None for _, n in sorted(Hq[q], key=lambda x: x[0])[:10000]] for q in QN]
        else: a = np.fromfile(f, dtype=[("i", "<u4"), ("s", "<f4")]).reshape(len(QN), -1); L_ = [[N.get(x) for x in r.tolist()] for r in a["i"]]
        for q, h in zip(QN, L_):
            c = lab[q]; T_ = ({m for m, d in al.items() if d == c and m != q}, {m for m, d in al.items() if lev(d, 1) == lev(c, 1) and d != c}, {m for m, d in al.items() if lev(d, 2) == lev(c, 2) and lev(d, 1) != lev(c, 1)}); R.append([len(set(h[:k]) & t) / len(t) if t else np.nan for k in cuts for t in T_])
        m = np.nanmean(R, 0); H[f] = np.array(R); print(f"{os.path.basename(f):22s}" + " | ".join("@%d fam %.3f sf %.3f fold %.3f" % (k, *m[3 * i:3 * i + 3]) for i, k in enumerate(cuts)), flush=True)
    np.save(B + "last_eval.npy", H, allow_pickle=True)
