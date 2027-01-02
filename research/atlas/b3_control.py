"""Control for A3: what does the coarse-trace ranking add, and does the result depend on TM-score as the judge? Queries: the pilot proteins that are in 0p-Atlas (p400a.keys).
Lists of equal length per query (the number of shared proteins in the published 32): coarse = min TM on the coarse trace; bits = Foldseek's string score of the same alignments; atlas = published list.
Judges on original coordinates, TM-align alignment: TM by the longer chain >= 0.5; LDDT >= 0.5 with at least half of the longer chain aligned. usage: b3_control.py ATLAS_DIR THREADS"""
import collections, glob, os, shutil, sqlite3, subprocess, sys, numpy as np
D, TH = sys.argv[1:]; M = "/dev/shm/zerop_master/atlas"; A = "/home/noahh/frontier_testbed/atlas"; FS = "/home/noahh/programs/foldseek/bin/foldseek"; N = 2026453; acn = lambda n: n[3:n.rindex("-F")]
acc = [r[0] for r in sqlite3.connect(f"file:{D}/atlas_data/protein_meta.sqlite?mode=ro", uri=True).execute("select uniprot from proteins order by dom_id")]; a2p = {}
for l in open(M + "/pad.lookup"): k, n, _ = l.split("\t"); a2p[acn(n)] = int(k)
d2p = np.array([a2p.get(a, -1) for a in acc]); p2d = np.full(len(a2p), -1); m = d2p >= 0; p2d[d2p[m]] = np.flatnonzero(m); qm = np.fromfile(M + "/qmap.u32", "<u4"); ok = np.flatnonzero(qm != 0xffffffff); p2s = np.zeros(len(a2p), np.int64); p2s[qm[ok]] = ok
T = np.memmap(D + "/atlas_data/top32_tids.u32", "<u4", "r", shape=(N, 32)); r = np.fromfile(M + "/alt.bin", [("q", "u4"), ("t", "u4"), ("tq", "f4"), ("tt", "f4"), ("n", "u2"), ("c", "u2")]); r = r[p2d[r["t"]] >= 0]; r = r[np.argsort(r["q"], kind="stable")]
parts = sorted(glob.glob(M + "/alt.[0-9]*"), key=lambda f: int(f.rsplit(".", 1)[1])); data = b"".join(open(f, "rb").read() for f in parts); bits = {}
for l in open(M + "/alt.index"): k, o, n = map(int, l.split()); bits[int(qm[k])] = [(int(f[1]), int(f[0])) for f in (x.split(b"\t", 2) for x in data[o:o + n - 1].split(b"\n") if x)]
L = {"coarse": {}, "bits": {}, "atlas": {}}; qs = []
for q in bits:
    if p2d[q] < 0: continue
    t = [int(d2p[x]) for x in T[p2d[q]] if x < N and x != p2d[q] and d2p[x] >= 0]
    if not t: continue
    qs.append(q); L["atlas"][q] = t; x = r[np.searchsorted(r["q"], q):np.searchsorted(r["q"], q, "right")]; L["coarse"][q] = [int(u) for u in x["t"][np.argsort(-np.minimum(x["tq"], x["tt"]))][:len(t)]]
    L["bits"][q] = [t_ for s, t_ in sorted(bits[q], key=lambda z: -z[0]) if t_ != q and p2d[t_] >= 0][:len(t)]
by = collections.defaultdict(set); [by[p2s[q]].add(p2s[t]) for a in L.values() for q in a for t in a[q]]; W = f"{M}/ctl"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W); open(W + "/p.tsv", "w").writelines(f"{q}\t{t}\t0\t0\n" for q in sorted(by) for t in sorted(by[q]))
e = dict(os.environ, CUDA_VISIBLE_DEVICES=""); run = lambda *c: subprocess.run([FS, *c, "--threads", TH, "-v", "1"], check=True, env=e, stdout=subprocess.DEVNULL); print(len(qs), "queries", sum(map(len, by.values())), "pairs", flush=True)
subprocess.run([FS, "tsv2db", W + "/p.tsv", W + "/p", "--output-dbtype", "7", "-v", "1"], check=True, env=e); run("tmalign", M + "/n", M + "/n", W + "/p", W + "/a", "--tmalign-fast", "0", "-a", "1"); run("convertalis", M + "/n", M + "/n", W + "/a", W + "/o.tsv", "--format-output", "query,target,qtmscore,ttmscore,lddt,qcov,tcov"); V = {}
for l in open(W + "/o.tsv"): q, t, *v = l.split("\t"); v = list(map(float, v)); V[a2p[acn(q)], a2p[acn(t)]] = (min(v[0], v[1]), v[2], min(v[3], v[4]))
shutil.rmtree(W); rng = np.random.default_rng(1)
for name, f in (("TM>=0.5", lambda v: v[0] >= .5), ("TM>=0.6", lambda v: v[0] >= .6), ("LDDT>=0.5, half aligned", lambda v: v[1] >= .5 and v[2] >= .5), ("LDDT>=0.6, 0.75 aligned", lambda v: v[1] >= .6 and v[2] >= .75)):
    U = {(q, t) for a in L.values() for q in a for t in a[q] if f(V.get((q, t), (0, 0, 0)))}; C = {a: np.array([sum((q, t) in U for t in L[a][q]) for q in qs]) for a in L}; s = f"{name:26s} union {len(U):5d} " + " ".join(f"{a} {c.sum() / max(1, len(U)):.3f} ({(c > 0).sum()} queries)" for a, c in C.items())
    for a in ("bits", "atlas"): d = C["coarse"] - C[a]; z = d[rng.integers(0, len(d), (2000, len(d)))].mean(1); s += f" | coarse-{a} {d.mean():+.2f} [{np.percentile(z, 2.5):+.2f}, {np.percentile(z, 97.5):+.2f}]"
    print(s)
