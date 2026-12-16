"""Phase 1 direction (1), follow-up: which middle score picks the 1000 entries that go to 3D rescoring?
middle.py ranked the vector top-K1 by raw stage-2 SW and lost positives as K1 grew (K1 50k < 10k), i.e. raw SW over many
candidates admits long AFDB entries. Variants, fixed before looking at results (no parameter fitted):
  vec   : vector order (= plain K1000 shortlist; reference)
  sw    : raw SW (= middle.py)
  swn   : SW / sqrt(min(Lq, Lt))   (the length normalisation of our stage-2 gate, phase 2)
  rrf   : reciprocal-rank fusion of vector rank and SW rank, 1/(60 + r_vec) + 1/(60 + r_sw)
  rrfn  : reciprocal-rank fusion of vector rank and swn rank
For each: top 1000 -> 3D rescoring (0p stage 3, tm-fast1) -> recall of exclusive SCOPe positives in the final top 100/300/1000.
Run on DEV queries to choose, on TEST queries to report. Reuses middle.py's candidate files where present.
usage: middle2.py DUMP_FILE_TAG K1 AFDB_DB_PREFIX QUERY_DB OUT_JSON   (GPU: queue job)"""
import sys, os, json, subprocess, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
tag, K1, ADB, QDB, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; S = os.environ.get("MIDDLE_DIR", "/dev/shm/zerop_master/p1f2"); os.makedirs(S, exist_ok=True)   # p1f* dirs feed the 0.5 M union truth
ENG = W + "/bin_fe/zerop_fe_gpu_v5"; SDB = "/home/noahh/frontier_testbed/data/prep/db/scope40"
STOCK = ["--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0", "--aa-weight", "1.4", "--rev", "--comp-bias"]
z = np.load(W + f"/phase1/contam/{tag}.npz"); qsel, top = z["qsel"], z["top"][:, :K1]
R3N = int(os.environ.get("MID_R3D_N", "1000"))   # 3D-rescore the top R3N by the stage-2 variant score; final list = top 1000 by final score
VARS = [v for v in os.environ.get("MID_VARIANTS", "").split(",") if v]   # restrict final variants (end-to-end timing runs)
PAD = -(1 << 40)   # padding of union candidate lists (make_union_dump.py): skipped everywhere
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
want = set(int(keys[r]) for r in np.unique(top[top >= 0])); k2n = {}; La = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: k2n[int(k)] = n
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split()
    if int(k) in want: La[k2n[int(k)]] = int(s_) - 2
Ls = {n: len(s) for n, s in zip(names, V.scope_3di(names))}; L = {**Ls, **La}
qn = [names[q] for q in qsel]
def tname(r): return names[-1 - r] if r < 0 else k2n[int(keys[r])]
def engine(cands, db, hits, rescore, K, tj):
    if os.path.exists(hits) and os.path.exists(tj): return json.load(open(tj))
    c = [ENG, "search", QDB, db, hits + ".tmp", "--cands-tsv", cands, "--topk", str(K), "--max-out", str(K if not rescore else 1000),
         "--no-exclude-self", "--timing-json", tj] + STOCK + (["--rescore3d", "--tm-fast1"] if rescore else [])
    t = time.time(); subprocess.run(c, check=True); w = time.time() - t; os.replace(hits + ".tmp", hits)
    j = json.load(open(tj)); j["wall_s"] = w; json.dump(j, open(tj, "w")); return j
def read(h):
    d = {}
    for l in open(h):
        p = l.split("\t"); d[(p[0], p[1])] = float(p[2])
    return d
key = f"{os.path.basename(tag)}_K{K1}"; res = {"tag": tag, "K1": K1, "n_queries": len(qsel), "query_db": QDB}
sw = {}; tim = {}
for part, db, sel in (("scope", SDB, lambda r: r < 0), ("afdb", ADB, lambda r: r >= 0)):
    cf = f"{S}/{key}_{part}.cands"
    if not os.path.exists(cf):
        with open(cf + ".tmp", "w") as f:
            for qi, q in enumerate(qn):
                for r in top[qi]:
                    if r != PAD and sel(r): f.write(f"{q}\t{tname(r)}\n")
        os.replace(cf + ".tmp", cf)
    tim[part] = engine(cf, db, f"{S}/{key}_{part}.swall.tsv", False, K1, f"{S}/{key}_{part}.swall.timing.json")
    sw.update(read(f"{S}/{key}_{part}.swall.tsv"))
res["stage2_timing"] = {p: {k: t.get(k) for k in ("total_pairs", "total_cells", "gcups", "stage2_s", "wall_s")} for p, t in tim.items()}
picks = {}
for qi, q in enumerate(qn):
    ts = [tname(r) for r in top[qi] if r != PAD]; n = len(ts)
    s_raw = np.array([sw.get((q, t), -1e9) for t in ts]); s_n = s_raw / np.sqrt([min(L[q], L[t]) for t in ts])
    rv = np.arange(n)
    def rank(x): r = np.empty(n, np.int64); r[np.argsort(-x, kind="stable")] = np.arange(n); return r
    sc = {"vec": -rv.astype(float), "sw": s_raw, "swn": s_n,
          "rrf": 1 / (60 + rv) + 1 / (60 + rank(s_raw)), "rrfn": 1 / (60 + rv) + 1 / (60 + rank(s_n))}
    for v, x in sc.items():
        if VARS and v not in VARS: continue
        o = np.argsort(-x, kind="stable")[:R3N]; picks.setdefault(v if R3N == 1000 else f"{v}_r3d{R3N}", {})[q] = [ts[i] for i in o]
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
B = [100, 300, 1000]; res["variants"] = {}
for v, pk in picks.items():
    fin = {}
    for part, db, isa in (("scope", SDB, False), ("afdb", ADB, True)):
        cf = f"{S}/{key}_{v}_{part}.top1k.cands"
        with open(cf, "w") as f:
            for q, lst in pk.items():
                for t in lst:
                    if t.startswith("AF-") == isa: f.write(f"{q}\t{t}\n")
        engine(cf, db, f"{S}/{key}_{v}_{part}.r3d.tsv", True, R3N, f"{S}/{key}_{v}_{part}.r3d.timing.json")
        fin.update(read(f"{S}/{key}_{v}_{part}.r3d.tsv"))
    fq = {}
    for (q, t), s in fin.items(): fq.setdefault(q, []).append((s, t))
    rec = {"family": [], "superfamily": [], "fold": []}; pre = {k: [] for k in rec}
    for q in qn:
        lst = [t for s, t in sorted(fq.get(q, []), reverse=True)]; sel = pk[q]
        for k in rec:
            n = npos.get((q, k), 0)
            if not n: continue
            hit = np.cumsum([lv(q, t) == k for t in lst]) if lst else np.zeros(1)
            rec[k].append([hit[min(b, len(hit)) - 1] / n for b in B])
            pre[k].append(sum(lv(q, t) == k for t in sel) / n)
    res["variants"][v] = {"final_recall": {k: np.mean(x, 0).tolist() for k, x in rec.items()},
                          "in_top1000_before_rescoring": {k: float(np.mean(x)) for k, x in pre.items()}}
    print(v, {k: [round(y, 3) for y in np.mean(x, 0)] for k, x in rec.items()}, flush=True)
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
