"""E40-E43 evaluation (2027-01-01): what ranking quality costs in bytes, without amino acids, with an LDDT reference, and with a wider neighbour pool.
  e40_eval.py pairs THREADS      TM-align (Foldseek tmalign, exact) for every (query, hit) pair in the first 1,000 of any list, missing ones only; appended to e_review/tmcache
  e40_eval.py lddt  THREADS      the same pairs of set A: TM-align and Foldseek 3Di+AA alignments with LDDT -> e_review/nm/e42/{tm,fs}.tsv
  e40_eval.py report             -> paper/data/nm_rate_curve.csv, nm_no_amino_acids.csv, nm_lddt_reference.csv
Definitions, fixed before the numbers were seen. Precision: share of the first k with TM-score >= 0.5, normalised by the query. Neighbours: the 100 entries of highest reference score for a query among the candidate pool.
Pool "paper": zerop v1 exhaustive top 5,000 and exhaustive Foldseek top 1,000. Pool "wide": in addition the first 1,000 of every list here and the domain-vector shortlist. LDDT reference: LDDT of the alignment x aligned
residues / query length, once over TM-align alignments and once over Foldseek's own 3Di + amino acid alignments. Intervals: 95 %, 10,000 bootstrap samples of SCOPe folds."""
import shutil, sys, os, glob, csv, json, pickle, subprocess, numpy as np
W = "/home/noahh/frontier_testbed/zerop_master"; B = "/home/noahh/frontier_testbed/ram_backup/zerop_master"; X = "/dev/shm/zp"; sys.path.insert(0, W + "/phase1")
import e_tm as E, vecs as V
E.SH = X; E.SDB = B + "/fs_scope/db"
names = V.scope_names(); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); D = "/home/noahh/zerop/paper/data/"
Q = {"A": [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]], "B": open(B + "/p1hb/queries.names").read().split()}
STEPS = ["exact", "0.3", "0.45", "0.6", "1.0", "1.5", "2.0"]
F = B + "/fs_scale/fs_gpu_%s_all.tsv"; FB = B + "/hb75/fs/fsgpu_%s_B75.tsv"
def lists(s):
    L = {("step", d): f"{X}/{d}.{s}.tsv" for d in STEPS}; L |= {("aa", f"{k} {t}"): f"{X}/aa_{s}/{k}{t}.{s}.tsv" for t in (0, 2) for k in ("rank", "aln")}
    P = F if s == "A" else FB
    L |= {("method", m): P % k for m, k in (("This work", "tmr_dp3k"), ("Foldseek-GPU without coordinates, 10,000", "noca_ms10keinf"), ("Foldseek-GPU, 10,000 candidates", "ms10keinf"), ("Foldseek-GPU, default", "default"))}
    if s == "A": L |= {("method", "zerop v2, 1,000 candidates"): B + "/v2/scale/v2_diag_r3d_all.tsv", ("method", "zerop v2, 10,000 candidates"): B + "/v2/scale/v2_diag_r3d_k10k_all.tsv", ("method", "Foldseek, exhaustive"): B + "/fs_fixed/fs_exhinf_all.tsv"}
    qs = set(Q[s]); R = {}
    for k, f in L.items():
        if not os.path.exists(f): print("missing", f); continue
        H = {}
        for l in open(f):
            p = l.rstrip("\n").split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
            if q in qs and q != t: H.setdefault(q, {}).setdefault(t, float(p[5 if k[0] == "aa" and k[1][:3] == "aln" else 2]))
        R[k] = {q: sorted(v, key=lambda t: -v[t])[:1000] for q, v in H.items()}
    return R
def cached(s):
    p = f"{X}/lists_{s}.pkl"
    if not os.path.exists(p): pickle.dump(lists(s), open(p, "wb"))
    return pickle.load(open(p, "rb"))
def domvec():
    z = np.load(W + "/e_review/nm/e38/dump_domains.npz"); keys = np.load("/home/noahh/frontier_testbed/data/afdb50_sample/vec/afdb.z3i8.keys.npy"); top = z["top"][:, :1000]; N = len(keys)
    need = {int(keys[i]) for i in np.unique(top) if i < N}; k2n = {}
    for l in open("/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50.lookup"):
        k, n, _ = l.split("\t", 2)
        if int(k) in need: k2n[int(k)] = n
    return {names[q]: [k2n[int(keys[i])] for i in top[j] if i < N and int(keys[i]) in k2n] for j, q in enumerate(z["qsel"])}
def paperpool():
    p = f"{X}/pool.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    qs = set(Q["A"]); cand = {q: {} for q in qs}
    for f in [B + "/p8s_500000/dense_truth50k.tsv"] + [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, 15)]:
        for l in open(f):
            p_ = l.split("\t")
            if p_[0] in qs and p_[1] != p_[0] and p_[1].startswith("AF-"): d = cand[p_[0]]; d[p_[1]] = max(float(p_[4]), d.get(p_[1], -1))
    L = cached("A")[("method", "Foldseek, exhaustive")]
    r = {q: {t for t, _ in sorted(cand[q].items(), key=lambda x: -x[1])[:5000]} | {t for t in L.get(q, []) if t.startswith("AF-")} for q in qs}
    pickle.dump(r, open(p, "wb")); return r
def union(s): return {(q, t) for R in cached(s).values() for q, v in R.items() for t in v}
BASE = [("method", "This work")]
def boot(s, d):
    qn = Q[s]; fold = [".".join(lab[q].split(".")[:2]) for q in qn]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold]); rng = np.random.default_rng(0)
    w = np.stack([np.bincount(x, minlength=len(fu)) for x in rng.integers(0, len(fu), (10000, len(fu)))])[:, fi].astype(float); return [float(x) for x in np.percentile((w @ d) / w.sum(1), [2.5, 97.5])]
def lddt(th):
    O = W + "/e_review/nm/e42"; os.makedirs(O, exist_ok=True); dv = domvec(); pairs = sorted(p for p in union("A") | {(q, t) for q, v in dv.items() for t in v} if p[1].startswith("AF-")); G = X + "/lddt"; os.makedirs(G, exist_ok=True)
    sk = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open(E.SDB + ".lookup")}; want = {t for _, t in pairs}; idx = {int(l.split("\t", 1)[0]) for l in open(E.ADB + ".index")}; ak = {}
    for l in open(E.ADB + ".lookup"):
        k, n, _ = l.split("\t", 2)
        if n in want and int(k) in idx: ak[n] = int(k)
    rows = sorted((sk[q], ak[t]) for q, t in pairs); open(G + "/p.tsv", "w").writelines(f"{a}\t{b}\t0\t0\n" for a, b in rows); print("pairs", len(rows), flush=True)
    sh = lambda *c: subprocess.run(["nice", "-n", "5", E.FS, *c, "-v", "1"], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=G)); T = ["--threads", str(th)]
    sh("tsv2db", G + "/p.tsv", G + "/pref", "--output-dbtype", "7")
    for k, c in (("fs", ["structurealign", E.SDB, E.ADB, G + "/pref", G + "/aln_fs", "--alignment-type", "2", "--sort-by-structure-bits", "0", "-e", "inf", "-a", "1"]), ("tm", ["tmalign", E.SDB, E.ADB, G + "/pref", G + "/aln_tm", "--tmalign-fast", "0", "-a", "1"])):
        if os.path.exists(f"{O}/{k}.tsv"): continue
        sh(*c, *T); sh("convertalis", E.SDB, E.ADB, f"{G}/aln_{k}", f"{G}/{k}.tsv", "--format-output", "query,target,lddt,nident,mismatch,qlen,qtmscore", *T); shutil.move(f"{G}/{k}.tsv", f"{O}/{k}.tsv"); print(k, "done", flush=True)
def report():
    tm = E.load_cache(); rows = []; truth = {}
    L = {s: cached(s) for s in "AB"}; pool = paperpool(); dv = domvec(); wide = {q: set(pool[q]) | {t for R in L["A"].values() for t in R.get(q, []) if t.startswith("AF-")} | set(dv.get(q, [])) for q in Q["A"]}
    for n, p in (("paper", pool), ("wide", wide)):
        truth[n] = {q: {t for _, t in sorted((-tm[q, t][0], t) for t in p[q] if (q, t) in tm)[:100]} for q in Q["A"]}; print("pool", n, sum(map(len, p.values())), "without TM", sum((q, t) not in tm for q in p for t in p[q]))
    print("neighbours of the paper pool kept in the wide pool", np.mean([len(truth["paper"][q] & truth["wide"][q]) / 100 for q in Q["A"]]))
    M = {}
    for s in "AB":
        un = 0
        for k, R in L[s].items():
            pr = lambda n: np.array([sum(tm.get((q, t), (0, 0))[0] >= .5 for t in R.get(q, [])[:n]) / n for q in Q[s]]); un += sum((q, t) not in tm for q in Q[s] for t in R.get(q, [])); M[s, k] = {"P@100": pr(100), "P@1000": pr(1000)}
            if s == "A":
                for n in truth:
                    for c in (100, 1000): M[s, k][f"N{n}@{c}"] = np.array([len(truth[n][q] & set(R.get(q, [])[:c])) / 100 for q in Q[s]])
        print("set", s, "pairs without TM-score", un)
    def enc(d, k):
        j = json.load(open(f"{W}/e_review/nm/e40/enc_exact_{d}.json")); return j[k]
    with open(D + "nm_rate_curve.csv", "w") as f:
        w = csv.writer(f); w.writerow(["coding step (A)", "error (A r.m.s.)", "largest error (A)", "bytes per residue", "set A P@1,000", "set A neighbours in top 100", "set B P@1,000", "minus original A P@1,000", "minus original A neighbours", "minus original B P@1,000"])
        for d in STEPS:
            k = ("step", d); o = ("step", "exact"); r = [f"{M['A', k]['P@1000'].mean():.4f}", f"{M['A', k]['Npaper@100'].mean():.4f}", f"{M['B', k]['P@1000'].mean():.4f}"]; ci = []
            for s, m in (("A", "P@1000"), ("A", "Npaper@100"), ("B", "P@1000")): x = M[s, k][m] - M[s, o][m]; c = boot(s, x); ci.append("" if d == "exact" else f"{x.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]")
            w.writerow([d, *( ["0", "0", "12"] if d == "exact" else [f"{enc(d, 'rmsd'):.3f}", f"{enc(d, 'maxdev'):.2f}", f"{enc(d, 'B_per_res_zcd'):.3f}"]), *r, *ci])
    with open(D + "nm_no_amino_acids.csv", "w") as f:
        w = csv.writer(f); w.writerow(["ranking", "alignment", "set A P@100", "set A P@1,000", "set A neighbours in top 100", "set B P@100", "set B P@1,000", "without minus with amino acids: A P@1,000", "A neighbours", "B P@1,000"])
        for r_, nm in (("aln", "alignment score"), ("rank", "3D ranking")):
            for t in (2, 0):
                k = ("aa", f"{r_} {t}"); o = ("aa", f"{r_} 2"); ci = []
                for s, m in (("A", "P@1000"), ("A", "Npaper@100"), ("B", "P@1000")): x = M[s, k][m] - M[s, o][m]; c = boot(s, x); ci.append("" if t == 2 else f"{x.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]")
                w.writerow([nm, "3Di + amino acids" if t else "3Di only", *(f"{M[s, k][m].mean():.4f}" for s, m in (("A", "P@100"), ("A", "P@1000"), ("A", "Npaper@100"), ("B", "P@100"), ("B", "P@1000"))), *ci])
    ld = {}
    for a in ("tm", "fs"):
        p = f"{W}/e_review/nm/e42/{a}.tsv"
        if os.path.exists(p):
            z = ld[a] = {}
            for l in open(p): x = l.split("\t"); z[x[0].replace(".pdb", ""), x[1]] = float(x[2]) * (int(x[3]) + int(x[4])) / int(x[5])
            U = {}; [U.setdefault(q, []).append((-v, t)) for (q, t), v in z.items()]; truth["l" + a] = {q: {t for _, t in sorted(U[q])[:100]} for q in Q["A"]}
    with open(D + "nm_lddt_reference.csv", "w") as f:
        ms = [("method", m) for m in ("This work", "Foldseek-GPU, 10,000 candidates", "Foldseek-GPU, default", "zerop v2, 10,000 candidates", "zerop v2, 1,000 candidates", "Foldseek, exhaustive")]; w = csv.writer(f)
        refs = [("paper", "TM-score, pool of the paper"), ("wide", "TM-score, wide pool")] + [("l" + a, {"tm": "LDDT over TM-align alignments", "fs": "LDDT over Foldseek alignments"}[a]) for a in ld]
        w.writerow(["reference for the 100 nearest neighbours", "method", "in top 100", "in top 1,000", "this work minus method, top 100", "top 1,000"])
        for r_, nm in refs:
            g = lambda k, c: np.array([len(truth[r_][q] & set(L["A"][k].get(q, [])[:c])) / 100 for q in Q["A"]])
            for k in ms:
                d = [g(ms[0], c) - g(k, c) for c in (100, 1000)]; ci = ["" if k == ms[0] else f"{x.mean():+.3f} [{boot('A', x)[0]:+.3f}, {boot('A', x)[1]:+.3f}]" for x in d]; w.writerow([nm, k[1], f"{g(k, 100).mean():.3f}", f"{g(k, 1000).mean():.3f}", *ci])
    for f in ("nm_rate_curve", "nm_no_amino_acids", "nm_lddt_reference"): print("\n" + f); print(open(D + f + ".csv").read())
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "pairs":
        os.makedirs(X + "/tmp", exist_ok=True); dv = domvec()
        for s in "AB": E.compute(union(s) | ({(q, t) for q, v in dv.items() for t in v} if s == "A" else set()), int(sys.argv[2]), "e40" + s)
    elif m == "lddt": lddt(int(sys.argv[2]))
    else: report()
