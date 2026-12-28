"""E35: search of the paper on 80 % of the full AFDB50 (every entry whose C-alpha record is in the first 102 GB of the archive) + SCOPe40.
 e35_af50.py lists  G ALN_A ALN_B    string.<set>.tsv (Foldseek's own order, first 1,000), pairs.npz (all hits: query key, FSDB key or SCOPe key), hits.keys (AFDB keys)
 e35_af50.py pref   G                prefilter tables of the same hits, for Foldseek's alignment with C-alpha (subset database and SCOPe database)
 e35_af50.py merge  G                ca.<set>.tsv from the two alignment tables, first 1,000 by bits
 e35_af50.py eval   G OUT.json THREADS   precision (exact TM-align, query-normalised >= 0.5) and SCOPe superfamily members in the first 100 / 1,000, 10,000 bootstrap samples of folds"""
import sys, os, glob, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import e_tm as E, vecs as V
W = E.W; SH = E.SH; L = os.environ.get("E35_FSDB", "/home/noahh/frontier_testbed/data/afdb50_large/fsdb/afdb50"); cmd, G = sys.argv[1:3]; PER = 4000000; QL = {"A": SH + "/fs_scale/q.lookup", "B": SH + "/p1hb/fq.lookup"}
def readdb(p):
    fs = [p] if os.path.exists(p) else sorted(glob.glob(p + ".[0-9]*"), key=lambda s: int(s.rsplit(".", 1)[1])); return b"".join(open(f, "rb").read() for f in fs)
if cmd == "lists":
    ix = np.fromfile(L + ".index", np.int64, sep=" ").reshape(-1, 3); arch = ix[np.argsort(ix[:, 1], kind="stable"), 0]; del ix    # archive order = store order
    k2 = np.fromfile(G + "/mem/db.key2id.u32", np.uint32); nst = len(glob.glob(G + "/store*.zcd")); scst = nst   # SCOPe is the last store of the search
    sn = open(G + "/scope.names").read().split(); sk = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(E.SDB + ".lookup")}; out = {}; keys = set(); tops = {}
    for S, a in zip("AB", sys.argv[3:5]):
        D = readdb(a); q_, t_, s_ = [], [], []; tops[S] = []
        for l in open(a + ".index"):
            q, o, n = map(int, l.split()); rows = [r.split(b"\t", 2)[:2] for r in D[o:o + n - 1].split(b"\n") if r]; ids = k2[np.array([int(r[0]) for r in rows], np.int64)] if rows else np.zeros(0, np.uint32)
            st, en = ids >> 28, (ids & 0xfffffff).astype(np.int64); sc = st == scst; key = np.where(sc, 0, arch[np.minimum(st.astype(np.int64) * PER + en, len(arch) - 1)])
            for i in np.nonzero(sc)[0]: key[i] = sk[sn[en[i]]]
            q_.append(np.full(len(ids), q)); t_.append(key); s_.append(sc); keys.update(key[~sc].tolist()); tops[S].append((q, key[:1000], sc[:1000], [r[1].decode() for r in rows[:1000]]))
        out |= {"q" + S: np.concatenate(q_), "t" + S: np.concatenate(t_), "s" + S: np.concatenate(s_)}
    np.savez(G + "/pairs.npz", **out); np.savetxt(G + "/hits.keys", np.array(sorted(keys)), fmt="%d"); need = {int(k) for S in tops for _, k, s, _ in tops[S] for k, x in zip(k, s) if not x}; nm = {}
    for l in open(L + ".lookup"):
        k, n, _ = l.split("\t", 2)
        if int(k) in need: nm[int(k)] = n
    rs = {v: k for k, v in sk.items()}
    for S in tops:
        qn = {int(l.split("\t")[0]): l.split("\t")[1] for l in open(QL[S])}
        with open(G + f"/string.{S}.tsv", "w") as f:
            for q, k, s, b in tops[S]:
                for x, y, z in zip(k, s, b): f.write(f"{qn[q]}\t{rs[int(x)] if y else nm[int(x)]}\t{z}\n")
    print(json.dumps({"hits": {S: int(len(out['q' + S])) for S in 'AB'}, "distinct_afdb_entries": len(keys), "stores": nst}))
elif cmd == "pref":
    z = np.load(G + "/pairs.npz")
    for S in "AB":
        for n, m in (("afdb", ~z["s" + S]), ("scope", z["s" + S])):
            q, t = z["q" + S][m], z["t" + S][m]; o = np.lexsort((t, q)); np.savetxt(G + f"/pref.{S}.{n}.tsv", np.stack([q[o], t[o], 0 * t[o], 0 * t[o]], 1), fmt="%d", delimiter="\t")
elif cmd == "merge":
    for S in "AB":
        H = {}
        for n in ("afdb", "scope"):
            for l in open(G + f"/ca.{S}.{n}.tsv"): q, t, b = l.split("\t")[:3]; H.setdefault(q, []).append((float(b), t))
        with open(G + f"/ca.{S}.tsv", "w") as f:
            for q, v in H.items(): f.writelines(f"{q}\t{t}\t{b}\n" for b, t in sorted(v, key=lambda x: -x[0])[:1000])
else:
    out, th = sys.argv[3], int(sys.argv[4]); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); names = V.scope_names(); sf = {}; [sf.setdefault(".".join(lab[n].split(".")[:3]), []).append(n) for n in names]
    qs = {"A": [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]], "B": open(SH + "/p1hb/queries.names").read().split()}; M = {"rescored, TM-score": "dp3k.%s.tm.tsv", "rescored, family": "dp3k.%s.bgeo.tsv", "rescored fast": "fast.%s.tm.tsv", "Foldseek without C-alpha": "string.%s.tsv", "Foldseek with C-alpha": "ca.%s.tsv"}
    LL = {S: {m: E.read_list([G + "/" + f % S], True, set(qs[S])) for m, f in M.items()} for S in "AB"}; pairs = {(q, t) for S in "AB" for l in LL[S].values() for q in qs[S] for t in l.get(q, [])[:1000]}
    E.ADB = G + "/sub"; tm = E.compute(pairs, th, os.environ.get("E35_TAG", "e35af50")); res = {"definition": __doc__, "pairs": len(pairs), "unassessed": sum(p not in tm for p in pairs if p[0] != p[1])}
    for S in "AB":
        qn = qs[S]; fold = [".".join(lab[q].split(".")[:2]) for q in qn]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold]); rng = np.random.default_rng(0)
        w = np.stack([np.bincount(x, minlength=len(fu)) for x in rng.integers(0, len(fu), (10000, len(fu)))])[:, fi].astype(float); mem = {q: {n for n in sf[".".join(lab[q].split(".")[:3])] if lab[n] != lab[q]} for q in qn}; has = np.array([len(mem[q]) > 0 for q in qn], float); X = {}
        for m, l in LL[S].items():
            g = {q: [tm.get((q, t), (0, 0))[0] >= .5 for t in l.get(q, [])[:1000]] for q in qn}; X[m] = {"P@100": np.array([sum(g[q][:100]) / 100 for q in qn]), "P@1000": np.array([sum(g[q]) / 1000 for q in qn]), **{f"sf@{k}": np.array([len(mem[q] & set(l.get(q, [])[:k])) / max(1, len(mem[q])) for q in qn]) for k in (100, 1000)}}
            res.setdefault(S, {})[m] = {k: float((v * (has if k[0] == "s" else 1)).sum() / (has.sum() if k[0] == "s" else len(qn))) for k, v in X[m].items()}; print(S, "%-26s" % m, {k: round(v, 3) for k, v in res[S][m].items()}, flush=True)
        for m in ("rescored, TM-score", "rescored, family"):
            for b in ("Foldseek without C-alpha", "Foldseek with C-alpha"):
                for k in X[m]: u = has if k[0] == "s" else np.ones(len(qn)); d = X[m][k] - X[b][k]; bc = (w * u * d).sum(1) / np.maximum((w * u).sum(1), 1); r = [float((u * d).sum() / u.sum())] + [float(x) for x in np.percentile(bc, [2.5, 97.5])]; res[S][f"{m} - {b} {k}"] = r; print("   ", m, "-", b, k, [round(x, 3) for x in r], flush=True)
    json.dump(res, open(out, "w"), indent=1)
