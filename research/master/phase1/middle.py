"""Phase 1 direction (1): a middle stage between the vector shortlist and the existing stages.
Vector top-K1 (K1 = 50,000; dump of scale_recall.py, 300 TEST queries, SCOPe40 + 0.5 M AFDB) -> 0p's int8
Smith-Waterman (stage 2, stock flags, no rescoring) over all K1 candidates -> top 1000 by SW -> 3D rescoring ->
final ranking. Pair scores do not depend on the database, so the SCOPe and AFDB parts run as two engine calls
and are merged. Reports recall of exclusive SCOPe positives (final top 100/300/1000) and the stage-2 throughput
(DP cells per second, cells = sum over pairs of Lq*Lt, x2 for fwd + rev) from the engine's timing JSON.
usage: middle.py DUMP_TAG K1 AFDB_DB_PREFIX OUT_JSON   (GPU: queue job)"""
import sys, os, json, subprocess, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
tag, K1, ADB, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; S = "/dev/shm/zerop_master/p1f"; os.makedirs(S, exist_ok=True)
ENG = W + "/bin_fe/zerop_fe_gpu_v5"; SDB = "/home/noahh/frontier_testbed/data/prep/db/scope40"; QDB = "/dev/shm/zerop_master/p1c/dump.t0@500000_q"
STOCK = ["--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0", "--aa-weight", "1.4", "--rev", "--comp-bias"]
z = np.load(W + f"/phase1/contam/dump50k.{tag}.npz"); qsel, top = z["qsel"], z["top"][:, :K1]
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
want = set(int(keys[r]) for r in np.unique(top[top >= 0])); k2n = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: k2n[int(k)] = n
qn = [names[q] for q in qsel]
def tname(r): return names[-1 - r] if r < 0 else k2n[int(keys[r])]
def engine(cands, db, hits, rescore, K, tj):
    if os.path.exists(hits) and os.path.exists(tj): return json.load(open(tj))
    c = [ENG, "search", QDB, db, hits, "--cands-tsv", cands, "--topk", str(K), "--max-out", str(min(K, 1000)), "--no-exclude-self", "--timing-json", tj] + STOCK + (["--rescore3d", "--tm-fast1"] if rescore else [])
    t = time.time(); subprocess.run(c, check=True); w = time.time() - t
    j = json.load(open(tj)); j["wall_s"] = w; json.dump(j, open(tj, "w")); return j
def read(h):
    d = {}
    for l in open(h):
        p = l.split("\t"); d[(p[0], p[1])] = float(p[2])
    return d
res = {"tag": tag, "K1": K1, "n_queries": len(qsel)}
# stage 2 over all K1 candidates, split by database
sw = {}; tim = {}
for part, db, sel in (("scope", SDB, lambda r: r < 0), ("afdb", ADB, lambda r: r >= 0)):
    cf = f"{S}/{tag}_K{K1}_{part}.cands"
    if not os.path.exists(cf):
        with open(cf + ".tmp", "w") as f:
            for qi, q in enumerate(qn):
                for r in top[qi]:
                    if sel(r): f.write(f"{q}\t{tname(r)}\n")
        os.replace(cf + ".tmp", cf)
    tim[part] = engine(cf, db, f"{S}/{tag}_K{K1}_{part}.sw.tsv", False, K1, f"{S}/{tag}_K{K1}_{part}.sw.timing.json")
    sw.update(read(f"{S}/{tag}_K{K1}_{part}.sw.tsv"))
res["stage2_timing"] = tim
# DP cells
Lq = {n: len(s) for n, s in zip(names, V.scope_3di(names))}
La = {}
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split()
    if int(k) in want: La[k2n[int(k)]] = int(s_) - 2
cells = 0
for qi, q in enumerate(qn):
    for r in top[qi]: cells += Lq[q] * (Lq[names[-1 - r]] if r < 0 else La[k2n[int(keys[r])]])
res["dp_cells_fwd"] = int(cells)
# top 1000 by SW, then rescoring
top1k = {}
for (q, t), s in sw.items(): top1k.setdefault(q, []).append((s, t))
fin = {}
for part, db, isa in (("scope", SDB, False), ("afdb", ADB, True)):
    cf = f"{S}/{tag}_K{K1}_{part}.top1k.cands"
    with open(cf, "w") as f:
        for q, lst in top1k.items():
            for s, t in sorted(lst, reverse=True)[:1000]:
                if t.startswith("AF-") == isa: f.write(f"{q}\t{t}\n")
    res[f"rescore_timing_{part}"] = engine(cf, db, f"{S}/{tag}_K{K1}_{part}.r3d.tsv", True, 1000, f"{S}/{tag}_K{K1}_{part}.r3d.timing.json")
    fin.update(read(f"{S}/{tag}_K{K1}_{part}.r3d.tsv"))
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
uni = set(open(W + "/phase0/split/scope11202_all.txt").read().split())
def lv(q, t):
    if t not in uni or t == q: return None
    a, b = lab[q].split("."), lab[t].split(".")
    return "family" if a == b else "superfamily" if a[:3] == b[:3] else "fold" if a[:2] == b[:2] else None
npos = {}
for q in qn:
    for t in uni:
        k = lv(q, t)
        if k: npos[(q, k)] = npos.get((q, k), 0) + 1
B = [100, 300, 1000]; rec = {"family": [], "superfamily": [], "fold": []}; rec_sw = {k: [] for k in rec}
fq = {}
for (qq, t), s in fin.items(): fq.setdefault(qq, []).append((s, t))
for q in qn:
    lst = sorted(fq.get(q, []), reverse=True)
    lsw = sorted(top1k.get(q, []), reverse=True)
    for k in rec:
        n = npos.get((q, k), 0)
        if not n: continue
        for L_, R_ in ((lst, rec), (lsw, rec_sw)):
            f = np.cumsum([lv(q, t) == k for _, t in L_] + [False]); R_[k].append([f[min(b, len(f)) - 1] / n for b in B])
res["final_recall"] = {k: np.mean(v, 0).tolist() for k, v in rec.items()}
res["sw_recall"] = {k: np.mean(v, 0).tolist() for k, v in rec_sw.items()}
res["vector_recall_at_K1"] = None
json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: res[k] for k in ("final_recall", "sw_recall", "dp_cells_fwd")}))
