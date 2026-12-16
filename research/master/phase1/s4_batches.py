"""S4 helper: split a middle-stage candidate list (e2e_cands.py output, lines 'query<TAB>target') into query batches and
write per-batch candidate files plus the AFDB row ids each batch needs (for a per-batch, GPU-resident expanded DB).
usage: s4_batches.py PREFIX BATCH_QUERIES OUTDIR"""
import sys, os, collections, numpy as np
pre, bq, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; os.makedirs(out, exist_ok=True)
G = collections.OrderedDict()
for l in open(pre + "_afdb.cands"):
    q, t = l.rstrip("\n").split("\t")[:2]; G.setdefault(q, []).append(t)
S = collections.defaultdict(list)
for l in open(pre + "_scope.cands"):
    q, t = l.rstrip("\n").split("\t")[:2]; S[q].append(t)
need = set(t for v in G.values() for t in v); n2k = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if n in need: n2k[n] = int(k)
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
qs = list(dict.fromkeys(list(G) + list(S)))
for b in range(0, len(qs), bq):
    d = f"{out}/b{b // bq:03d}"; os.makedirs(d, exist_ok=True); bqs = qs[b:b + bq]; ts = set()
    with open(d + "/afdb.cands", "w") as f:
        for q in bqs:
            for t in G.get(q, []): f.write(f"{q}\t{t}\n"); ts.add(n2k[t])
    with open(d + "/scope.cands", "w") as f:
        for q in bqs:
            for t in S.get(q, []): f.write(f"{q}\t{t}\n")
    rows = np.searchsorted(keys, np.array(sorted(ts))); np.savetxt(d + "/ids.txt", rows, fmt="%d")
print(len(qs), "queries", (len(qs) + bq - 1) // bq, "batches")
