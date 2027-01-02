"""E2/E4 of the referee plan: does a coarse trace rank as well as the original when queries are full-length AlphaFold models, for every normalisation of the TM-score and every query length?
Fixed before the run: 400 pilot queries (random AFDB cluster representatives, never used to choose a setting), 3.7 M targets, all 10,000 candidates of the 3Di scan (ala.*, not trimmed).
Same program (zatlas) on two coordinate sets: coarse = decoded 0.45 A trace, exact = original C-alpha. bits = Foldseek's string score. exact1k = exact, but only for the 1,000 best candidates by bits.
Judge: TM-align (Foldseek, fast) on original coordinates of the union of all first-100 lists. Neighbours = the 100 best of the union under the same normalisation: query, target, mean of both, min of both.
Added after the first result (2 January 2027): the ranker drops pairs below TM 0.3, so many lists hold fewer than 100 structures and the "100 best" then contain unrelated ones. The second block ("real") counts only
neighbours with a judge's TM >= 0.5 under the same normalisation, over queries that have any; both blocks are reported.
usage: c1_fulllen.py THREADS -> /home/noahh/frontier_testbed/atlas/c1/{rows.tsv,summary.txt}"""
import collections, glob, os, shutil, subprocess, sys, numpy as np
TH = sys.argv[1]; M = "/dev/shm/zerop_master/atlas"; A = "/home/noahh/frontier_testbed/atlas"; O = A + "/c1"; W = M + "/c1"; FS = "/home/noahh/programs/foldseek/bin/foldseek"; os.makedirs(O, exist_ok=True); os.makedirs(W, exist_ok=True)
def rms(x, y):   # after superposition: the codec stores every trace in its own frame
    x = x - x.mean(0); y = y - y.mean(0); U, S, V = np.linalg.svd(x.T @ y); return np.sqrt((((x @ (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V)) - y) ** 2).sum(1).mean())
e = dict(os.environ, CUDA_VISIBLE_DEVICES=""); qm = np.fromfile(M + "/qmap.u32", "<u4"); off = np.fromfile(M + "/ca.off", "<u8").astype(np.int64); ok = np.flatnonzero(qm != 0xffffffff); p2n = np.zeros(len(off) - 1, np.int64); p2n[qm[ok]] = ok
parts = sorted(glob.glob(M + "/ala.[0-9]*"), key=lambda f: int(f.rsplit(".", 1)[1])); data = b"".join(open(f, "rb").read() for f in parts); bits = {}
for l in open(M + "/ala.index"): k, o, n = map(int, l.split()); q = int(qm[k]); bits[q] = [t for s, t in sorted(((int(f[1]), int(f[0])) for f in (x.split(b"\t", 2) for x in data[o:o + n - 1].split(b"\n") if x)), key=lambda z: -z[0]) if t != q]
del data; need = np.array(sorted({t for v in bits.values() for t in v} | set(bits))); print(len(bits), "queries", len(need), "distinct structures", flush=True)
if not os.path.exists(W + "/exact.done"):   # original coordinates in the layout of ca.xyz (sparse file)
    ix = np.array([l.split() for l in open(M + "/n_ca.index")], np.int64); ix = ix[np.argsort(ix[:, 0])]; j = np.searchsorted(ix[:, 0], p2n[need]); assert (ix[j, 0] == p2n[need]).all(); raw = np.memmap(M + "/n_ca", np.uint8, "r")
    out = np.memmap(W + "/exact.xyz", "<f4", "w+", shape=(int(off[-1]) * 3,)); coarse = np.memmap(M + "/ca.xyz", "<f4", "r"); dev = []
    for p, (_, o, n) in zip(need.tolist(), ix[j].tolist()):
        a, b = int(off[p]), int(off[p + 1]); L = b - a; z = raw[o:o + n]
        if n >= 12 * L: x = z[:12 * L].view("<f4") if (o % 4 == 0) else np.frombuffer(z[:12 * L].tobytes(), "<f4")
        else:
            assert n - 8 == 6 * L or n - 7 == 6 * L, (p, L, n); s = z.tobytes(); x = np.empty(3 * L, "f4"); h = 0
            for d in range(3): x[d * L] = np.frombuffer(s, "<i4", 1, h)[0] / 1000; x[d * L + 1:(d + 1) * L] = (np.frombuffer(s, "<i4", 1, h)[0] + np.cumsum(np.frombuffer(s, "<i2", L - 1, h + 4).astype(np.int64))) / 1000; h += 4 + 2 * (L - 1)
        out[3 * a:3 * b] = x
        if len(dev) < 20000 and L >= 20: dev.append(rms(x.reshape(3, L).T.astype(float), np.array(coarse[3 * a:3 * b], float).reshape(3, L).T))
    out.flush(); dev = np.array(dev); print("r.m.s. distance original - decoded: median %.3f, 99 %% %.3f, max %.3f" % (np.median(dev), np.percentile(dev, 99), dev.max()), flush=True); assert np.percentile(dev, 99) < 0.3
    shutil.copy(M + "/ca.off", W + "/exact.off"); open(W + "/exact.done", "w")
for n, c in (("coarse", M + "/ca"), ("exact", W + "/exact")):
    if not os.path.exists(f"{W}/{n}.bin"): print(n, subprocess.run([A + "/zatlas", "rank", c, M + "/ala", M + "/qmap.u32", f"{W}/{n}.bin", TH, "0"], check=True, capture_output=True, text=True).stdout.strip(), flush=True)
NORM = {"query": lambda a, b: a, "target": lambda a, b: b, "mean": lambda a, b: (a + b) / 2, "min": np.minimum}; L = collections.defaultdict(dict)
for n in ("coarse", "exact"):
    r = np.fromfile(f"{W}/{n}.bin", [("q", "u4"), ("t", "u4"), ("tq", "f4"), ("tt", "f4"), ("n", "u2"), ("c", "u2")]); r = r[np.argsort(r["q"], kind="stable")]
    for q in bits:
        x = r[np.searchsorted(r["q"], q):np.searchsorted(r["q"], q, "right")]; k1 = np.isin(x["t"], bits[q][:1000])
        for z, f in NORM.items():
            s = f(x["tq"], x["tt"]); i = np.argsort(-s, kind="stable"); L[n, z][q] = x["t"][i][:100].tolist()
            if n == "exact": L["exact1k", z][q] = x["t"][i][k1[i]][:100].tolist()
for z in NORM: L["bits", z] = {q: v[:100] for q, v in bits.items()}
by = collections.defaultdict(set); [by[p2n[q]].add(p2n[t]) for D in L.values() for q in D for t in D[q]]; open(W + "/p.tsv", "w").writelines(f"{q}\t{t}\t0\t0\n" for q in sorted(by) for t in sorted(by[q])); print("judged pairs", sum(map(len, by.values())), flush=True)
run = lambda *c: subprocess.run([FS, *c, "--threads", TH, "-v", "1"], check=True, env=e, stdout=subprocess.DEVNULL); subprocess.run([FS, "tsv2db", W + "/p.tsv", W + "/p", "--output-dbtype", "7", "-v", "1"], check=True, env=e)
run("tmalign", M + "/n", M + "/n", W + "/p", W + "/a", "--tmalign-fast", "1", "-a", "1"); run("convertalis", M + "/n", M + "/n", W + "/a", W + "/o.tsv", "--format-output", "query,target,qtmscore,ttmscore")
acn = lambda n: n[3:n.rindex("-F")]; a2p = {acn(l.split("\t")[1]): int(l.split("\t")[0]) for l in open(M + "/pad.lookup")}; V = {}
for l in open(W + "/o.tsv"): q, t, a, b = l.split("\t"); V[a2p[acn(q)], a2p[acn(t)]] = (float(a), float(b))
miss = sum((int(q), int(t)) not in V for D in L.values() for q in D for t in D[q]); qs = sorted(bits); ln = np.array([off[q + 1] - off[q] for q in qs]); rng = np.random.default_rng(1); R = None
def ci(d): b = d[R].mean(1); return "%+.4f [%+.4f, %+.4f]" % (d.mean(), *np.percentile(b, [2.5, 97.5]))
with open(O + "/summary.txt", "w") as h, open(O + "/rows.tsv", "w") as g:
    def P(s): print(s, flush=True); h.write(s + "\n")
    P(f"{len(qs)} queries, length quartiles {np.percentile(ln, [0, 25, 50, 75, 100])}, judged {len(V)}, list entries without a TM-align result {miss}"); g.write("norm\tquery\tlength\tmethod\trecall100\n")
    for z, f in NORM.items(): P(f"lists shorter than 100, TM by {z}: " + " ".join(f"{m} {np.mean([len(L[m, z][q]) < 100 for q in qs]):.2f}" for m in ("coarse", "exact", "bits", "exact1k")))
    for real, z in ((r, z) for r in (0, 1) for z in NORM):
        f = NORM[z]; rec = {m: [] for m in ("coarse", "exact", "bits", "exact1k")}; has = []; tot = 0
        for q in qs:
            U = {t for (m, zz), D in L.items() if zz == z for t in D[q]}; s = sorted(U, key=lambda t: (-f(*V.get((q, t), (0, 0))), t)); T = {t for t in s[:100] if not real or f(*V.get((q, t), (0, 0))) >= .5}; has.append(len(T) > 0); tot += len(T)
            for m in rec: rec[m].append(len(T & set(L[m, z][q])) / max(1, len(T)))
        hs = np.array(has); rec = {m: np.array(v)[hs] for m, v in rec.items()}; ln_ = ln[hs]; R = rng.integers(0, hs.sum(), (10000, hs.sum())); qs_ = [q for q, x in zip(qs, has) if x]; real or [g.write(f"{z}\t{q}\t{l}\t{m}\t{rec[m][i]:.3f}\n") for i, (q, l) in enumerate(zip(qs_, ln_)) for m in rec]
        P(f"{'real, ' if real else ''}TM by {z:6s} ({hs.sum()} queries, {tot} neighbours) " + " ".join(f"{m} {v.mean():.3f}" for m, v in rec.items()) + " | coarse-exact " + ci(rec["coarse"] - rec["exact"]) + " | coarse-bits " + ci(rec["coarse"] - rec["bits"]) + " | exact1k-exact " + ci(rec["exact1k"] - rec["exact"]))
        for a, b in ((0, 100), (100, 200), (200, 400), (400, 10 ** 6)):
            m = (ln_ >= a) & (ln_ < b); P(f"    length {a}-{b}: {m.sum()} queries, " + " ".join(f"{k} {v[m].mean():.3f}" for k, v in rec.items()))
