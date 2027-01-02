"""Pass marks A2 and A3 on finished chunks. usage: b2_confirm.py ATLAS_DIR NQUERY THREADS CHUNK.bin...
For NQUERY random query proteins present in both node sets: our list (sorted by min TM) and the published top-32 list, both restricted to shared proteins and both cut to the same length
(the number of shared proteins in their 32). Every pair of either list is scored by exact TM-align (Foldseek tmalign --tmalign-fast 0) on the original coordinates.
Result: confirmed pairs (TM by the longer chain >= 0.5 / 0.55) per list and in the union."""
import collections, os, random, shutil, sqlite3, subprocess, sys, numpy as np
D, NQ, TH = sys.argv[1], int(sys.argv[2]), sys.argv[3]; M = "/dev/shm/zerop_master/atlas"; A = "/home/noahh/frontier_testbed/atlas"; FS = "/home/noahh/programs/foldseek/bin/foldseek"; N = 2026453
acc = [r[0] for r in sqlite3.connect(f"file:{D}/atlas_data/protein_meta.sqlite?mode=ro", uri=True).execute("select uniprot from proteins order by dom_id")]
a2p = {}; 
for l in open(M + "/pad.lookup"): k, n, _ = l.split("\t"); a2p[n[3:n.rindex("-F")]] = int(k)
d2p = np.array([a2p.get(a, -1) for a in acc]); p2d = np.full(len(a2p), -1); m = d2p >= 0; p2d[d2p[m]] = np.flatnonzero(m); qm = np.fromfile(M + "/qmap.u32", "<u4"); ok = np.flatnonzero(qm != 0xffffffff); p2s = np.zeros(len(a2p), np.int64); p2s[qm[ok]] = ok
off = np.fromfile(M + "/ca.off", "<u8").astype(np.int64); ln = np.diff(off); dt = [("q", "u4"), ("t", "u4"), ("tq", "f4"), ("tt", "f4"), ("n", "u2"), ("c", "u2")]
r = np.concatenate([np.fromfile(f, dt) for f in sys.argv[4:]]); r = r[(p2d[r["q"]] >= 0) & (p2d[r["t"]] >= 0)]; r = r[np.argsort(r["q"], kind="stable")]; chunks = [os.path.basename(f)[:-4] for f in sys.argv[4:]]
qs = [int(qm[int(k)]) for c in chunks for k in open(f"{A}/chunks/{c}").read().split()]; qs = [q for q in qs if p2d[q] >= 0]; random.Random(1).shuffle(qs); qs = qs[:NQ]
T = np.memmap(D + "/atlas_data/top32_tids.u32", "<u4", "r", shape=(N, 32)); ours = {}; th = {}
for q in qs:
    t = [int(x) for x in T[p2d[q]] if x < N and x != p2d[q]]; t = [int(d2p[x]) for x in t if d2p[x] >= 0]; x = r[np.searchsorted(r["q"], q):np.searchsorted(r["q"], q, "right")]; s = np.minimum(x["tq"], x["tt"]); o = np.argsort(-s)[:len(t)]; th[q] = t; ours[q] = [int(u) for u in x["t"][o]]
pr = sorted({(q, t) for q in qs for t in ours[q] + th[q]}); W = f"/dev/shm/zerop_master/atlas/conf_{os.getpid()}"; os.makedirs(W); print(len(qs), "queries", len(pr), "pairs", flush=True)
by = collections.defaultdict(list); [by[p2s[q]].append(p2s[t]) for q, t in pr]
open(W + "/p.tsv", "w").writelines(f"{q}\t{t}\t0\t0\n" for q in sorted(by) for t in by[q]); e = dict(os.environ, CUDA_VISIBLE_DEVICES=""); run = lambda *c: subprocess.run([FS, *c], check=True, env=e, stdout=subprocess.DEVNULL)
run("tsv2db", W + "/p.tsv", W + "/p", "--output-dbtype", "7", "-v", "1"); run("tmalign", M + "/n", M + "/n", W + "/p", W + "/a", "--tmalign-fast", "0", "-a", "1", "--threads", TH, "-v", "1"); run("createtsv", M + "/n", M + "/n", W + "/a", W + "/a.tsv", "--threads", TH, "-v", "1") if 0 else None
run("convertalis", M + "/n", M + "/n", W + "/a", W + "/o.tsv", "--format-output", "query,target,qtmscore,ttmscore", "--threads", TH, "-v", "1"); tm = {}
for l in open(W + "/o.tsv"): q, t, a, b = l.split("\t"); tm[a2p[q[3:q.rindex("-F")]], a2p[t[3:t.rindex("-F")]]] = min(float(a), float(b))
shutil.rmtree(W); mine = {(int(a), int(b)): min(c, d) for a, b, c, d in zip(r["q"], r["t"], r["tq"], r["tt"])}; print("scored", len(tm))
x = np.array([(tm.get((q, t), 0), mine[q, t]) for q in qs for t in ours[q]]); s = x[x[:, 1] >= .5]; print(f"A2: our pairs with min TM >= 0.5: {len(s)}; exact TM-align >= 0.45: {(s[:, 0] >= .45).mean():.3f}, >= 0.5: {(s[:, 0] >= .5).mean():.3f}; difference ours - exact, percentiles 5/50/95 {np.percentile(s[:, 1] - s[:, 0], [5, 50, 95]).round(3)}")
for c in (.5, .55, .6, .7):
    u = {(q, t) for q, t in pr if tm.get((q, t), 0) >= c}; a = sum((q, t) in u for q in qs for t in ours[q]); b = sum((q, t) in u for q in qs for t in th[q]); qa = len({q for q in qs if any((q, t) in u for t in ours[q])}); qb = len({q for q in qs if any((q, t) in u for t in th[q])})
    d = np.array([sum((q, t) in u for t in ours[q]) - sum((q, t) in u for t in th[q]) for q in qs]); g = np.random.default_rng(1).integers(0, len(d), (2000, len(d))); z = d[g].mean(1); all_ = sum((q, t) in mine and mine[q, t] >= .4 for q, t in u)
    print(f"A3 TM>={c}: union {len(u)}; same length lists: ours {a} ({a / max(1, len(u)):.3f}), 0p-Atlas {b} ({b / max(1, len(u)):.3f}); per query {d.mean():+.3f} [{np.percentile(z, 2.5):+.3f}, {np.percentile(z, 97.5):+.3f}]; queries with a partner {qa} / {qb}; union pairs anywhere in our full list {all_ / max(1, len(u)):.3f}")
