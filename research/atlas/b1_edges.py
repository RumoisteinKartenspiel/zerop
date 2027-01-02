"""Our neighbours against the published top-32 graph of 0p-Atlas v1, for query proteins and targets present in both. usage: b1_edges.py ATLAS_DIR RANK.bin PAD.lookup OUT.tsv"""
import sys, sqlite3, numpy as np
D, B, LK, OUT = sys.argv[1:]; N = 2026453
acc = [r[0] for r in sqlite3.connect(f"file:{D}/atlas_data/protein_meta.sqlite?mode=ro", uri=True).execute("select uniprot from proteins order by dom_id")]
name = {}; a2k = {}
for l in open(LK): k, n, _ = l.split("\t"); name[int(k)] = n; a2k[n[3:n.rindex("-F")]] = int(k)
d2k = np.array([a2k.get(a, -1) for a in acc], np.int64); k2d = np.full(len(name), -1, np.int64); m = d2k >= 0; k2d[d2k[m]] = np.flatnonzero(m)
mm = lambda f, t: np.memmap(f"{D}/atlas_data/{f}", t, "r", shape=(N, 32)); T, Q, R = mm("top32_tids.u32", "<u4"), mm("top32_tm_q.f32", "<f4"), mm("top32_tm_t.f32", "<f4")
r = np.fromfile(B, dtype=[("q", "u4"), ("t", "u4"), ("tq", "f4"), ("tt", "f4"), ("n", "u2"), ("c", "u2")]); r = r[np.argsort(r["q"], kind="stable")]; qs = np.unique(r["q"]); qs = qs[k2d[qs] >= 0]
rows = []; 
for q in qs:
    x = r[np.searchsorted(r["q"], q):np.searchsorted(r["q"], q, "right")]; ours = {int(k2d[t]): (a, b) for t, a, b in zip(x["t"], x["tq"], x["tt"]) if k2d[t] >= 0}; d = int(k2d[q]); th = {}
    for t, a, b in zip(T[d], Q[d], R[d]):
        if t < N and t != d and d2k[t] >= 0: th[int(t)] = (float(a), float(b))
    for t in ours.keys() | th.keys(): a = ours.get(t, (-1, -1)); b = th.get(t, (-1, -1)); rows.append((d, t, *a, *b))
a = np.array(rows, float); np.savetxt(OUT, a, fmt="%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f", header="dom_q dom_t ours_q ours_t atlas_q atlas_t"); mo, mt = a[:, 2:4].min(1), a[:, 4:6].min(1); print("queries", len(qs), "pairs", len(a))
both = (mo >= 0) & (mt >= 0); print("both lists", both.sum(), "TM difference (min) ours - atlas, percentiles 5 50 95", np.percentile((mo - mt)[both], [5, 50, 95]))
for c in (.5, .55, .6, .7): print(f"min TM>={c}: atlas pairs {(mt >= c).sum()}, of these in our list {(both & (mt >= c)).sum()}; our pairs {(mo >= c).sum()}, of these in the atlas top 32 {(both & (mo >= c)).sum()}; queries with a partner: ours {len(np.unique(a[mo >= c, 0]))}, atlas {len(np.unique(a[mt >= c, 0]))}")
