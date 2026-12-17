"""E3 / E4b (review 2026-12-16): independent TM-align truth (Foldseek tmalign, exact, --tmalign-fast 0) with one shared
pair cache (a pair's TM does not depend on the database size). Cache: e_review/tmcache/*.tsv (query,target,qtm,ttm,...);
the verifier's tables (verify/ind*/tm_*.tsv) are read as well.
  e_tm.py rerank SIZE [THREADS]   E4b: Foldseek-GPU --max-seqs 10000 -e inf list -> TM-align on the top 10,000 (and 1,000)
                                  candidates -> rerank lists by TM(shorter chain) = max(qTM, tTM) and by TM(query) = qTM.
                                  SIZE 500000 | 5000000 | all. Lists are written where the evaluators find Foldseek-GPU lists.
  e_tm.py pooled OUT.json [THREADS] [--no-compute]
                                  E3: pooled top-1000 of all compared lists per scale (05A, 5M, 75M, 05B) -> TM-align of
                                  every pooled pair -> P@100/300/1000 under TM(shorter) >= 0.5 and TM(query) >= 0.5, paired
                                  fold-cluster and per-query bootstrap (10,000) vs the baselines. Lists missing are skipped."""
import shutil
import sys, os, re, glob, json, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"; C = W + "/e_review/tmcache"; os.makedirs(C, exist_ok=True)
FS = "/home/noahh/programs/foldseek/bin/foldseek"; SDB = SH + "/fs_scope/db"; ADB = "/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50"
FMT = "query,target,qtmscore,ttmscore,alntmscore,evalue,bits,qlen,tlen"

def load_cache():
    tm = {}
    for f in glob.glob(C + "/part_*.tsv") + glob.glob(W + "/verify/ind*/tm_*.tsv"):
        for l in open(f):
            p = l.split("\t", 5)
            tm[(p[0], p[1])] = (float(p[2]), float(p[3]))
    return tm

def compute(pairs, threads, tag):
    """TM-align the given (q, t) name pairs that are not cached; appends a cache part. Returns the cache."""
    tm = load_cache(); todo = sorted(p for p in pairs if p not in tm and p[0] != p[1])
    print(tag, "pairs", len(pairs), "to compute", len(todo), flush=True)
    if not todo: return tm
    sk = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(SDB + ".lookup")}
    afn = {t for _, t in todo if t.startswith("AF-")}; ak = {}
    for l in open(ADB + ".lookup"):
        k, n, _ = l.split("\t", 2)
        if n in afn: ak.setdefault(n, []).append(int(k))
    idx = set(int(l.split("\t", 1)[0]) for l in open(ADB + ".index"))
    akk = {n: [k for k in v if k in idx] for n, v in ak.items()}
    X = f"{SH}/tmp/etm_{tag}_{os.getpid()}"; os.makedirs(X, exist_ok=True); env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=SH + "/tmp")
    nskip = 0
    for part, T in (("scope", SDB), ("afdb", ADB)):
        with open(f"{X}/pref.tsv", "w") as f:
            n = 0
            for q, t in sorted(todo, key=lambda x: (sk.get(x[0], -1), x[1])):
                if q not in sk: nskip += 1; continue
                if part == "scope" and not t.startswith("AF-"):
                    if t in sk: f.write(f"{sk[q]}\t{sk[t]}\t0\t0\n"); n += 1
                    else: nskip += 1
                elif part == "afdb" and t.startswith("AF-"):
                    if len(akk.get(t, [])) == 1: f.write(f"{sk[q]}\t{akk[t][0]}\t0\t0\n"); n += 1
                    else: nskip += 1
        if not n: continue
        for c in ([FS, "tsv2db", f"{X}/pref.tsv", f"{X}/pref", "--output-dbtype", "7", "-v", "1"],
                  [FS, "tmalign", SDB, T, f"{X}/pref", f"{X}/aln", "--threads", str(threads), "--tmalign-fast", "0", "-a", "1", "-v", "1"],
                  [FS, "convertalis", SDB, T, f"{X}/aln", f"{X}/tm.tsv", "--format-output", FMT, "--threads", str(threads), "-v", "1"]):
            subprocess.run(["nice", "-n", "10"] + c, check=True, env=env)
        out = f"{C}/part_{tag}_{part}_{os.getpid()}.tsv"; shutil.move(f"{X}/tm.tsv", out + ".tmp"); os.replace(out + ".tmp", out)
        subprocess.run(["rm", "-rf", f"{X}/pref", f"{X}/aln"] + glob.glob(f"{X}/pref.*") + glob.glob(f"{X}/aln.*") + glob.glob(f"{X}/pref_*"), check=False)
    subprocess.run(["rm", "-rf", X], check=False)
    print(tag, "pairs without a unique DB key (counted false):", nskip, flush=True)
    return load_cache()

def read_list(files, strip=True, qs=None):
    H = {}
    for f in files:
        if not os.path.exists(f): continue
        for l in open(f):
            p = l.split("\t", 4); q, t = p[0], p[1]
            if strip: q, t = q.replace(".pdb", ""), t.replace(".pdb", "")
            if qs is None or q in qs: H.setdefault(q, []).append((float(p[2]), t))
    R = {}
    for q, v in H.items():
        seen, L = set(), []
        for _, t in sorted(v, key=lambda x: -x[0]):
            if t != q and t not in seen: seen.add(t); L.append(t)
        R[q] = L
    return R

RR = {"500000": (SH + "/fs_fixed/fsgpu_ms10keinf_500000.tsv", SH + "/fs_fixed/fsgpu_%s_500000.tsv"),
      "5000000": (W + "/scratch/fsg_5000000/fsgpu_ms10keinf_5000000.tsv", W + "/scratch/fsg_5000000/fsgpu_%s_5000000.tsv"),
      "all": (SH + "/fs_scale/fs_gpu_ms10keinf_all.tsv", SH + "/fs_scale/fs_gpu_%s_all.tsv")}

def rerank(size, threads):
    src, pat = RR[size]; assert os.path.exists(src), "missing Foldseek-GPU ms10k -e inf list " + src + " (run e4_fsgpu_einf.sh first)"
    L = read_list([src]); pairs = {(q, t) for q, v in L.items() for t in v[:10000]}
    tm = compute(pairs, threads, "rr" + size)
    for nm, N, f in (("rr10kS", 10000, lambda a: max(a)), ("rr10kQ", 10000, lambda a: a[0]), ("rr1kS", 1000, lambda a: max(a))):
        o = pat % nm
        with open(o + ".tmp", "w") as g:
            for q, v in L.items():
                for t in v[:N]:
                    if (q, t) in tm: g.write(f"{q}\t{t}\t{f(tm[(q, t)]):.4f}\n")
        os.replace(o + ".tmp", o); print("wrote", o, flush=True)

def scale_lists(SC, qs):
    sz = {"05A": "500000", "5M": "5000000", "75M": "all", "05B": None}[SC]
    keep = re.compile(r"(t0\+csls|sum0\.5\+csls|sum0\.5-wccn0\.1\+csls|u20_wccn10k_(gp|km)10k).*K(3000|10000|20000)_swn(_r3d(1000|3000|5000))?$")
    mid = glob.glob(SH + "/p1hb/*_scope.r3d.tsv") if sz is None else [f for f in glob.glob(SH + f"/*/*@{sz}_K*_scope.r3d.tsv") if "dump50kB" not in f]
    lists = {}
    for f in sorted(mid):
        b = os.path.basename(f).replace("_scope.r3d.tsv", "")
        if keep.search(b): lists[os.path.basename(os.path.dirname(f)) + ":" + b] = read_list([f, f.replace("_scope.", "_afdb.")], False, qs)
    fs = {"05B": glob.glob(SH + "/p1hb/fs/*.tsv"), "05A": glob.glob(SH + "/fs_fixed/fs*_500000.tsv"),
          "5M": glob.glob(SH + "/fs_fixed/fs*_5000000.tsv") + glob.glob(W + "/scratch/fsg_5000000/fsgpu_*_5000000.tsv"),
          "75M": glob.glob(SH + "/fs_scale/fs_gpu_*_all.tsv") + glob.glob(SH + "/fs_fixed/fs_exhinf_all.tsv")}[SC]
    fs += glob.glob(SH + "/v2/scale/v2_diag_r3d_" + {"05A": "500000", "5M": "5000000", "75M": "all"}.get(SC, "none") + ".tsv")   # zerop v2 (paper-table baseline)
    for f in sorted(fs):
        b = os.path.basename(f)[:-4]
        if b.startswith(("fsgpu", "fs_gpu", "fs_exhinf", "v2_diag")) or b in ("fs_exh_500000", "fs_exh_B"): lists[b] = read_list([f], True, qs)
    return lists

def pooled(out, threads, compute_ok):
    names = V.scope_names(); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
    qA = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]; qB = open(SH + "/p1hb/queries.names").read().split()
    res = {"truth": "Foldseek tmalign exact on the pooled top-1000 of all compared lists; positive = TM >= 0.5 (shorter chain = max(qTM, tTM); query = qTM); unassessed pairs count false", "scales": {}}
    for SC in ("05A", "05B", "5M", "75M"):
        qn = qB if SC == "05B" else qA; qs = set(qn); lists = scale_lists(SC, qs)
        if not lists: continue
        pairs = {(q, t) for L in lists.values() for q in qn for t in L.get(q, [])[:1000]}
        tm = compute(pairs, threads, "pool" + SC) if compute_ok else load_cache()
        r = {"n_lists": len(lists), "n_pooled_pairs": len(pairs), "unassessed": int(sum(p not in tm for p in pairs)), "methods": {}, "paired": {}}
        PQ = {}
        for m, L in lists.items():
            PQ[m] = {}
            for kind, f in (("shorter", lambda a: max(a)), ("query", lambda a: a[0])):
                for b in (100, 300, 1000):
                    PQ[m][(kind, b)] = np.array([sum(f(tm[(q, t)]) >= 0.5 for t in L.get(q, [])[:b] if (q, t) in tm) / b for q in qn])
            r["methods"][m] = {f"P@{b}_{k}": float(PQ[m][(k, b)].mean()) for k in ("shorter", "query") for b in (100, 300, 1000)}
            r["methods"][m]["mean_list_len"] = float(np.mean([len(L.get(q, [])) for q in qn]))
            print(SC, "%-90s" % m[-90:], " ".join(f"{k[0]}{b} {PQ[m][(k, b)].mean():.3f}" for k in ("shorter", "query") for b in (100, 1000)), flush=True)
        rng = np.random.default_rng(0); R = 10000; nq = len(qn); idx = rng.integers(0, nq, (R, nq))
        fold = [".".join(lab[q].split(".")[:2]) for q in qn]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold])
        cw = rng.integers(0, len(fu), (R, len(fu))); wq = np.stack([np.bincount(x, minlength=len(fu)) for x in cw])[:, fi].astype(np.float64)
        base = [m for m in lists if re.search(r"(fsgpu_default|fs_gpu_default|fsgpu_ms10keinf|fs_gpu_ms10keinf|fs_exhinf|rr10kS)", m)]
        for a_ in [m for m in lists if ":" in m]:
            for b_ in base:
                for k in ("shorter", "query"):
                    for b in (100, 1000):
                        d = PQ[a_][(k, b)] - PQ[b_][(k, b)]; bs = d[idx].mean(1); bc = (wq * d).sum(1) / wq.sum(1)
                        r["paired"][f"{a_} - {b_} @{b} {k}"] = {"mean": float(d.mean()), "query_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "fold_ci": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]}
        res["scales"][SC] = r
        json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)

if __name__ == "__main__":
    th = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 16
    if sys.argv[1] == "rerank": rerank(sys.argv[2], th)
    elif sys.argv[1] == "pooled": pooled(sys.argv[2], th, "--no-compute" not in sys.argv)
