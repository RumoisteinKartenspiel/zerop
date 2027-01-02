"""SCOPe40 all entries (11,211), 487 queries of unseen development folds: true relatives found before the 1st and 5th false hit (false = other fold), Foldseek's definition.
usage: l15_scope.py sub NAME             letters of the SCOPe rows -> big/s40.NAME.{u8}, s40.off, s40.u16
       l15_scope.py lift NAME OUT        lscan2 output with SCOPe entry numbers -> big/NAME_s40.out with the numbers of the 7.5 M database (for l13_rank.py rank NAME_s40)
       l15_scope.py eval NAME ...        orders by scan score, TM-scores and products; zerop v2 from v2_dev.sh (searched SCOPe40 alone)"""
import sys, numpy as np
D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; AV = sys.argv[1:]; R = np.load(B + "rows.npy", allow_pickle=True); R = sorted((int(i), n) for i, n in R); rid = np.array([i for i, _ in R]); nm = np.array([n for _, n in R]); QN = [l.strip() for l in open(D + "val.names")]; lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
if AV[0] == "sub":
    off = np.fromfile(B + "db.off", "<u8").astype(np.int64); L = off[rid + 1] - off[rid]; ix = np.concatenate([np.arange(off[i], off[i + 1]) for i in rid]); np.memmap(B + AV[1] + ".u8", np.uint8, "r")[ix].tofile(B + f"s40.{AV[1]}.u8"); np.memmap(B + "pair.u16", "<u2", "r")[ix].tofile(B + "s40.u16"); np.r_[0, np.cumsum(L)].astype("<u8").tofile(B + "s40.off"); print(len(rid), "domains")
elif AV[0] == "lift": a = np.fromfile(AV[2], dtype=[("i", "<u4"), ("s", "<f4")]); a["i"] = rid[a["i"]]; a.tofile(B + AV[1] + "_s40.out")
else:
    pos = {n: k for k, n in enumerate(nm)}; C = np.array([lab[n] for n in nm]); lv = [C] + [np.array([c.rsplit(".", k)[0] for c in C]) for k in (1, 2)]; off = np.fromfile(B + "db.off", "<u8").astype(np.int64)
    def curve(S):   # S [queries, domains] scores; mean over queries with relatives
        out = []
        for z, q in enumerate(QN):
            k = pos[q]; s = S[z].copy(); s[k] = -np.inf; o = np.argsort(-s, kind="stable")[:-1]; fp = np.cumsum(lv[2][o] != lv[2][k]); r = []
            for x in (1, 5):
                h = o[fp < x]
                for t in (lv[0] == C[k], (lv[1] == lv[1][k]) & (C != C[k]), (lv[2] == lv[2][k]) & (lv[1] != lv[1][k])): t = t.copy(); t[k] = False; r.append(t[h].sum() / t.sum() if t.any() else np.nan)
            out.append(r)
        return np.array(out)
    def show(n, S): m = np.nanmean(curve(S), 0); print(f"{n:42s} 1st false: fam {m[0]:.3f} sf {m[1]:.3f} fold {m[2]:.3f} | 5th: fam {m[3]:.3f} sf {m[4]:.3f} fold {m[5]:.3f}", flush=True)
    V = np.full((len(QN), len(nm)), -1e9); Vt = V.copy(); qi = {q: z for z, q in enumerate(QN)}
    for l in open(D + "v2/scope_on_10000.tsv"):
        p = l.rstrip("\n").split("\t"); a, b = qi[p[0].replace(".pdb", "")], pos.get(p[1].replace(".pdb", ""))
        if b is not None: V[a, b] = float(p[2]); Vt[a, b] = float(p[3])
    show("zerop v2 (its own score)", V)
    for f in AV[1:]:
        a = np.fromfile(B + f + "_s40.out", dtype=[("i", "<u4"), ("s", "<f4")]).reshape(len(QN), -1); S = np.zeros(V.shape); ta = np.zeros(V.shape); tb = ta.copy(); S[np.arange(len(QN))[:, None], np.searchsorted(rid, a["i"])] = np.minimum(a["s"], 4000)
        b = np.fromfile(B + f + "_s40.bin", np.dtype([("q", "<u4"), ("t", "<u4"), ("a", "<f4"), ("b", "<f4"), ("n", "<u2"), ("c", "<u2")])); rq = {int(rid[pos[q]]): z for q, z in qi.items()}; z = np.array([rq[x] for x in b["q"].tolist()]); t = np.searchsorted(rid, b["t"]); ta[z, t] = b["a"]; tb[z, t] = b["b"]
        mn, me, mx = np.minimum(ta, tb), (ta + tb) / 2, np.maximum(ta, tb); show(f + " scan", S)
        for n, x in (("TM query", ta), ("TM min", mn), ("TM mean", me), ("TM max", mx)): show(f"{f} {n}", x + 1e-9 * S)
        for n, x in (("min", mn), ("mean", me), ("max", mx), ("query", ta)):
            for p in (.25, .5, 1.): show(f"{f} scan^{p} x TM {n}", S ** p * (x + .05))
