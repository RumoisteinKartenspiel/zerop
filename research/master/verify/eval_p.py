"""Independent recomputation of structure precision@k (fixed denominator) for 'ours' vs Foldseek exhaustive.
Writes verify/eval_p.out.txt and verify/perquery_<size>.tsv. CPU only."""
import sys, os, collections, numpy as np, pandas as pd
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"; OUT = W + "/verify"
names = V.scope_names(); qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]
QN = [names[i] for i in qsel]; QS = set(QN)
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
log = open(OUT + "/eval_p.out.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

def load_truth(f):
    T = collections.defaultdict(set); nrow = 0; per_q_rows = collections.Counter()
    for ch in pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 4], names=["q", "t", "tm"], dtype={"q": str, "t": str, "tm": np.float32}, chunksize=5_000_000):
        ch = ch[ch.q.isin(QS)]; nrow += len(ch); per_q_rows.update(ch.q.values)
        ch = ch[(ch.tm >= 0.5) & (ch.q != ch.t)]
        for q, t in zip(ch.q.values, ch.t.values): T[q].add(t)
    return T, nrow, per_q_rows

def load_list(files, strip=False, scorecol=2):
    H = collections.defaultdict(list); raw = collections.Counter(); selfhits = 0; dups = 0; pdbsuf = 0
    for f in files:
        for l in open(f):
            p = l.rstrip("\n").split("\t"); q, t = p[0], p[1]
            if ".pdb" in q or ".pdb" in t: pdbsuf += 1
            if strip: q, t = q.replace(".pdb", ""), t.replace(".pdb", "")
            raw[q] += 1
            if q == t: selfhits += 1; continue
            H[q].append((float(p[scorecol]), t))
    L = {}
    for q, v in H.items():
        v.sort(key=lambda x: -x[0]); seen = set(); o = []
        for s, t in v:
            if t in seen: dups += 1; continue
            seen.add(t); o.append(t)
        L[q] = o
    return L, dict(raw=raw, selfhits=selfhits, dups=dups, pdbsuf=pdbsuf)

def prec(L, T, k):
    return np.array([len(set(L.get(q, [])[:k]) & T[q]) / k for q in QN if T[q]])

def boot(d, qv, R=10000, seed=0):
    rng = np.random.default_rng(seed); n = len(d)
    idx = rng.integers(0, n, (R, n)); bq = d[idx].mean(1)
    fold = np.array([".".join(lab[q].split(".")[:2]) for q in qv]); fu, fi = np.unique(fold, return_inverse=True)
    S = np.bincount(fi, weights=d, minlength=len(fu)); C = np.bincount(fi, minlength=len(fu)).astype(float)
    cw = rng.integers(0, len(fu), (R, len(fu))); num = S[cw].sum(1); den = C[cw].sum(1); bc = num / den
    return (np.percentile(bq, [2.5, 97.5]), np.percentile(bc, [2.5, 97.5]), len(fu), (bq <= 0).mean(), (bc <= 0).mean())

# --- truth ---
TS, n0, rq0 = load_truth(SH + "/runs/up_gpu_all_dense_r3d1_aa1.4.tsv")
P("SCOPe truth file: rows for set-A queries", n0, "queries present", len(rq0), "max rows/query", max(rq0.values()), "min", min(rq0.values()))
TD, n1, rq1 = load_truth(SH + "/p8s_500000/dense_truth50k.tsv")
P("dense_truth50k: rows for set-A", n1, "queries present", len(rq1), "max rows/query", max(rq1.values()), "min", min(rq1.values()))
TC = collections.defaultdict(set)
for c in range(1, 15):
    Tc, nc, rqc = load_truth(W + f"/phase1/truth5M/chunk{c}.tm04.tsv")
    for q, v in Tc.items(): TC[q] |= v
    P(f"chunk{c}: rows(TM>=0.4 kept) {nc} queries {len(rqc)} max rows/query {max(rqc.values())}")
T05 = {q: TS[q] | TD[q] for q in QN}
T75 = {q: TS[q] | TD[q] | TC[q] for q in QN}
P("truth 0.5M: queries non-empty", sum(1 for q in QN if T05[q]), "mean size", np.mean([len(T05[q]) for q in QN]), "mean SCOPe part", np.mean([len(TS[q]) for q in QN]))
P("truth 7.5M: queries non-empty", sum(1 for q in QN if T75[q]), "mean size", np.mean([len(T75[q]) for q in QN]))
# disjointness of AFDB parts
ov = sum(len(TD[q] & TC[q]) for q in QN); P("overlap dense50k vs chunks (should be 0):", ov)

LISTS = {
 "0.5M": {"ours_gp10k": ([SH + f"/p1f2/u20_wccn10k_gp10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
          "ours_km10k": ([SH + f"/p1f2/u20_wccn10k_km10k@500000_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
          "fs_exh_fixed": ([SH + "/fs_fixed/fs_exh_500000.tsv"], True),
          "fs_exh_scale(unfixed)": ([SH + "/fs_scale/fs_exh_500000.tsv"], True)},
 "7.5M": {"ours_gp10k": ([SH + f"/p1u5/dump50k.u20_wccn10k_gp10k@all_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
          "ours_km10k": ([SH + f"/p1u5/dump50k.u20_wccn10k_km10k@all_K20000_swn_r3d5000_{s}.r3d.tsv" for s in ("scope", "afdb")], False),
          "fs_exh_all": ([SH + "/fs_scale/fs_exh_all.tsv"], True)}}
FSREF = {"0.5M": "fs_exh_fixed", "7.5M": "fs_exh_all"}
for size, LS in LISTS.items():
    T = T05 if size == "0.5M" else T75; qv = [q for q in QN if T[q]]
    P(f"\n===== {size}: queries used {len(qv)} / {len(QN)}")
    LL = {}
    for m, (fs, strip) in LS.items():
        L, st = load_list(fs, strip); LL[m] = L
        lens = np.array([len(L.get(q, [])) for q in QN]); extra = set(L) - QS
        P(f"{m:24s} mean_len {lens.mean():7.1f} min {lens.min()} max {lens.max()} n>1000 {int((lens > 1000).sum())} queries_missing {sum(1 for q in QN if q not in L)} extra_queries {len(extra)} selfhits {st['selfhits']} dup_targets {st['dups']} rows_with_.pdb {st['pdbsuf']}")
        for k in (100, 1000):
            P(f"    P@{k} = {prec(L, T, k).mean():.4f}")
        P(f"    frac AF targets in top1000: {np.mean([np.mean([t.startswith('AF-') for t in L.get(q, [])[:1000]] or [0]) for q in QN]):.3f}")
    ref = LL[FSREF[size]]; pq = {"query": qv}
    for m in LL:
        for k in (100, 1000): pq[f"{m}@{k}"] = prec(LL[m], T, k)
    pd.DataFrame(pq).to_csv(OUT + f"/perquery_{size}.tsv", sep="\t", index=False, float_format="%.4f")
    for m in [x for x in LL if x.startswith("ours")]:
        for k in (100, 1000):
            d = prec(LL[m], T, k) - prec(ref, T, k)
            ciq, cic, nf, pq0, pc0 = boot(d, qv)
            P(f"  {m} - {FSREF[size]} @{k}: mean {d.mean():+.4f}  per-query 95%CI [{ciq[0]:+.4f},{ciq[1]:+.4f}]  fold-cluster({nf} folds) 95%CI [{cic[0]:+.4f},{cic[1]:+.4f}]  wins/ties/losses {int((d>0).sum())}/{int((d==0).sum())}/{int((d<0).sum())}  P(boot<=0) q={pq0:.4f} fold={pc0:.4f}")
    if size == "0.5M":
        a, b = LL["fs_exh_fixed"], LL["fs_exh_scale(unfixed)"]
        same_scope = np.mean([[t for t in a.get(q, []) if not t.startswith("AF-")] == [t for t in b.get(q, []) if not t.startswith("AF-")] for q in QN])
        jac = np.mean([len(set(a.get(q, [])) & set(b.get(q, []))) / max(1, len(set(a.get(q, [])) | set(b.get(q, [])))) for q in QN])
        P(f"  fs_fixed vs fs_scale @0.5M: identical SCOPe-target order frac {same_scope:.3f}; mean Jaccard of full target sets {jac:.3f}")
