"""Phase 1 (coordinator 22:40, item 3): candidate lists from a union of sources at a fixed total budget, written in the
dump format that middle2.py reads (qsel = SCOPe query indices, top = AFDB row >= 0 or -1 - SCOPe index; rows padded with
PAD when a list is shorter than the budget, middle2 skips PAD). Sources are taken round-robin (rank 1 of each source,
then rank 2, ...) up to each source's quota, duplicates dropped, then optionally filled from a fill source.
Source spec: vec:<dump tag>:<quota> (our vector order, phase1/contam/<tag>.npz) | tsv:<hits tsv>:<quota> (query, target,
score; sorted by score) | ung:<ungapped npz>:<quota>. usage: make_union_dump.py OUT_TAG BUDGET FILL(vec tag|none) SRC [SRC ...]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; PAD = -(1 << 40)
out, B, fill = sys.argv[1], int(sys.argv[2]), sys.argv[3]; srcs = sys.argv[4:]
names = V.scope_names(); sidx = {n: i for i, n in enumerate(names)}
keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); assert np.all(np.diff(keys) > 0)
ref = np.load(W + "/phase1/contam/" + os.environ.get("UNION_REF", "dump50k.sum0.5+csls@500000") + ".npz")   # query set of the dumps (UNION_REF: hold-out B); qsel = ref["qsel"]; qn = [names[q] for q in qsel]
n2k = None
def name_rows(tsv, quota):
    global n2k
    if n2k is None:
        n2k = {}
        for l in open(D + "/fsdb/afdb50.lookup"):
            k, n, _ = l.split("\t"); n2k[n] = int(k)
    H = {}
    for l in open(tsv):
        p = l.rstrip("\n").split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
        if t == q: continue
        H.setdefault(q, []).append((float(p[2]), t))
    rows = []
    for q in qn:
        lst = [t for _, t in sorted(H.get(q, []), key=lambda x: -x[0])][:quota]; r = []
        for t in lst:
            if t.startswith("AF-"):
                k = n2k.get(t); i = np.searchsorted(keys, k) if k is not None else -1
                if k is not None and i < len(keys) and keys[i] == k: r.append(int(i))
            elif t in sidx: r.append(-1 - sidx[t])
        rows.append(r)
    return rows
lists = []
for s in srcs:
    kind, path, quota = s.split(":", 1)[0], s.split(":", 1)[1].rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])
    if kind == "vec":
        z = np.load(f"{W}/phase1/contam/{path}.npz"); assert np.array_equal(z["qsel"], qsel); lists.append([list(map(int, r[:quota])) for r in z["top"]])
    elif kind == "ung":
        z = np.load(path); assert np.array_equal(z["qsel"], qsel); lists.append([list(map(int, r[:quota])) for r in z["top"]])
    else: lists.append(name_rows(path, quota))
F = np.load(f"{W}/phase1/contam/{fill}.npz")["top"] if fill != "none" else None
top = np.full((len(qn), B), PAD, np.int64); stats = []
for qi in range(len(qn)):
    seen, out_r = set(), []
    for rank in range(max(len(L[qi]) for L in lists)):
        for L in lists:
            if rank < len(L[qi]) and L[qi][rank] not in seen and len(out_r) < B: seen.add(L[qi][rank]); out_r.append(L[qi][rank])
    stats.append(len(out_r))
    if F is not None:
        for r in F[qi]:
            if len(out_r) >= B: break
            if int(r) not in seen: seen.add(int(r)); out_r.append(int(r))
    top[qi, :len(out_r)] = out_r
np.savez(f"{W}/phase1/contam/{out}.npz", qsel=qsel, top=top)
print(out, "budget", B, "union size before fill: mean", np.mean(stats), "min", np.min(stats), "after fill: mean", float((top != PAD).sum(1).mean()))
