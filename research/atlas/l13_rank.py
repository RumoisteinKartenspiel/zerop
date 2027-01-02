"""7.5 M development benchmark, second stage: the 10,000 candidates of a scan are aligned (Foldseek strings, no coordinates) and ranked by TM-score, as in the atlas run.
usage: l13_rank.py coords THREADS                  m_all_ca -> big/ca.{xyz,off}, entries in key order (error 0.13 A per axis as in l8_encode.py)
       l13_rank.py rank NAME THREADS               big/NAME.out -> big/NAME.bin   (queries: val.names)
       l13_rank.py eval NAME [NAME ...]            recall and precision of the orders by scan score, TM-score and both"""
import sys, os, subprocess, time, numpy as np, multiprocessing as mp
AV = sys.argv[1:]; D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; R = D + "rk/"; F = "/home/noahh/frontier_testbed/ram_backup/zerop_master/fs_scale/m_all"; S = "/home/noahh/frontier_testbed/ram_backup/zerop_master/fs_scope/db"; FG = "/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu"; Z = "/home/noahh/frontier_testbed/atlas/zatlas"
QN = [l.strip() for l in open(D + "val.names")]; lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
if AV[0] == "coords":
    K = np.load(B + "ix_ca.npy"); off = np.fromfile(B + "db.off", "<u8").astype(np.int64); n = len(off) - 1; assert (K[:, 0] == np.arange(n)).all(); f = np.memmap(F + "_ca", np.uint8, "r"); X = np.memmap(B + "ca.xyz", "<f4", "w+", shape=(3 * off[-1],))
    def one(r):
        g = np.random.default_rng(r[0])
        for k in range(*r):
            L = int(off[k + 1] - off[k]); b = f[K[k, 1]:K[k, 1] + K[k, 2]]
            if len(b) >= 12 * L and len(b) - 12 * L <= 2: x = np.frombuffer(b.tobytes(), "<f4", 3 * L).reshape(3, L)
            else:
                b = b.tobytes(); x = np.empty((3, L), np.float32); w = 4 + 2 * (L - 1)
                for a in range(3): v = np.empty(L, np.int64); v[0] = int.from_bytes(b[a * w:a * w + 4], "little", signed=True); v[1:] = np.frombuffer(b, "<i2", L - 1, a * w + 4); x[a] = np.cumsum(v) / 1000.
            X[3 * off[k]:3 * off[k + 1]] = (x + g.normal(0, .13, x.shape)).astype(np.float32).ravel()
    with mp.get_context("fork").Pool(int(AV[1])) as P: list(P.imap_unordered(one, [(a, min(n, a + 20000)) for a in range(0, n, 20000)]))
    off.astype("<u8").tofile(B + "ca.off"); print("coordinates", n)
elif AV[0] == "rank":
    nm, th = AV[1], AV[2]; t0 = time.time(); key = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open(S + ".lookup")}; ks = np.array([key[q] for q in QN]); o = np.argsort(ks); a = np.fromfile(B + nm + ".out", dtype=[("i", "<u4"), ("s", "<f4")]).reshape(len(QN), -1); a["s"] = np.minimum(a["s"], 4000)
    if not os.path.exists(R + "q.index"): open(R + "keys", "w").write("".join(f"{k}\n" for k in ks[o])); subprocess.run([FG, "createsubdb", R + "keys", S, R + "q", "--subdb-mode", "1", "-v", "1"], check=True); [os.remove(R + x) for x in os.listdir(R) if x.startswith("q_ca")]
    rows = {n: int(i) for i, n in np.load(B + "rows.npy", allow_pickle=True)}; qm = np.full(max(key.values()) + 1, 0xffffffff, "<u4")
    for q in QN: qm[key[q]] = rows[q]
    qm.tofile(R + "qmap.u32"); p = R + nm + ".pf"; pos = 0
    with open(p, "wb") as f, open(p + ".index", "w") as g:
        for z in o: b = "".join(f"{i}\t{int(s)}\t0\n" for i, s in zip(a["i"][z].tolist(), (a["s"][z] * 10).tolist())).encode() + b"\0"; f.write(b); g.write(f"{ks[z]}\t{pos}\t{len(b)}\n"); pos += len(b)
    open(p + ".dbtype", "wb").write((7).to_bytes(4, "little")); e = dict(os.environ, CUDA_VISIBLE_DEVICES=""); t1 = time.time()
    subprocess.run([FG, "structurealign", R + "q", D + "m", p, R + nm + ".al", "-a", "-e", "inf", "--sort-by-structure-bits", "0", "--threads", th, "-v", "1"], check=True, env=e); t2 = time.time()
    subprocess.run([Z, "rank", B + "ca", R + nm + ".al", R + "qmap.u32", B + nm + ".bin", th, "0.0"], check=True); print(nm, "prepared %.0f s, aligned %.0f s, ranked %.0f s" % (t1 - t0, t2 - t1, time.time() - t2))
else:
    T = np.dtype([("q", "<u4"), ("t", "<u4"), ("a", "<f4"), ("b", "<f4"), ("n", "<u2"), ("c", "<u2")]); N = {int(i): n for i, n in np.load(B + "rows.npy", allow_pickle=True)}; rows = {n: i for i, n in N.items()}; al = {n: lab[n] for n in N.values()}; lev = lambda c, i: c.rsplit(".", i)[0]; off = np.fromfile(B + "db.off", "<u8").astype(np.int64); Ln = np.diff(off)
    for nm in AV[1:]:
        a = np.fromfile(B + nm + ".out", dtype=[("i", "<u4"), ("s", "<f4")]).reshape(len(QN), -1); a["s"] = np.minimum(a["s"], 4000); b = np.fromfile(B + nm + ".bin", T); b = b[np.argsort(b["q"], kind="stable")]; qs = b["q"]; print(nm, "pairs", a.size, "ranked", len(b)); res = {}
        for z, q in enumerate(QN):
            r = rows[q]; lo, hi = np.searchsorted(qs, [r, r + 1]); w = b[lo:hi]; ia = a["i"][z]; sc = a["s"][z]; so = np.argsort(ia); tq = np.zeros(len(ia)); tt = tq.copy(); j = np.searchsorted(ia[so], w["t"]); tq[so[j]] = w["a"]; tt[so[j]] = w["b"]; keep = ia != r; hn = np.array([N.get(x, "") for x in ia.tolist()]); c = lab[q]
            sets = [{m for m, d in al.items() if d == c and m != q}, {m for m, d in al.items() if lev(d, 1) == lev(c, 1) and d != c}, {m for m, d in al.items() if lev(d, 2) == lev(c, 2) and lev(d, 1) != lev(c, 1)}]; mx = np.maximum(tq, tt); mean = (tq + tt) / 2; lg = np.log(np.maximum(sc, 1e-3))
            for k, v in {"scan score": sc, "TM query": tq, "TM max": mx, "TM mean": mean, "TM min": np.minimum(tq, tt), "TM mean x scan": mean * sc, "TM mean x sqrt scan": mean * np.sqrt(sc), "TM query x sqrt scan": tq * np.sqrt(sc), "TM max x sqrt scan": mx * np.sqrt(sc)}.items():
                o = np.argsort(-np.where(keep, v, -1), kind="stable"); h = hn[o]; res.setdefault(k, []).append([len(set(h[:n_]) & s) / len(s) if s else np.nan for n_ in (100, 1000) for s in sets])
        for k, v in res.items(): m = np.nanmean(v, 0); print(f"  {k:22s} @100 fam {m[0]:.3f} sf {m[1]:.3f} fold {m[2]:.3f} | @1000 fam {m[3]:.3f} sf {m[4]:.3f} fold {m[5]:.3f}", flush=True)
