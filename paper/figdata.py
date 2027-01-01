"""Data for the figures that show structures and curves (needs the run records; the results are committed in data/fig_*).
  fig_recall_curve.csv   share of the 100 nearest neighbours among the first k hits, set A, 7.5 million entries
  fig_codec.json         one SCOPe domain, original C-alpha trace and the trace decoded at a step of 0.45 A
  fig_examples.json      query and target superposed, for neighbours that only the 3D ranking places among the first 100
  fig_perquery.csv       per query: precision at 1,000 and neighbours in the first 100
Files that lived on the RAM disk are read from $ZEROP_SHM (default: the backup on disk)."""
import csv, glob, json, os, struct, subprocess, sys, tempfile
import numpy as np
W = "/home/noahh/frontier_testbed/zerop_master"
SH = os.environ.get("ZEROP_SHM", "/home/noahh/frontier_testbed/ram_backup/zerop_master")
DATA = "/home/noahh/frontier_testbed/data"
sys.path.insert(0, W + "/h_codec/py"); sys.path.insert(0, "/home/noahh/FoldFusion")
names = open("/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_all.txt").read().split()


def read_tm():
    tm = {}
    for f in glob.glob(W + "/e_review/tmcache/part_*.tsv") + glob.glob(W + "/verify/ind*/tm_*.tsv"):
        for l in open(f):
            p = l.split("\t", 5); tm[(p[0], p[1])] = (float(p[2]), float(p[3]))
    return tm


def read_list(f, qs, col=2):
    H = {}
    for l in open(f):
        p = l.rstrip("\n").split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
        if q in qs: H.setdefault(q, []).append((float(p[col]), t))
    R = {}
    for q, v in H.items():
        seen, L = set(), []
        for s, t in sorted(v, key=lambda x: -x[0]):
            if t not in seen and t != q: seen.add(t); L.append(t)
        R[q] = L
    return R


def main():
    import pickle
    cache = os.environ.get("FIGCACHE", "/tmp") + "/zerop_fig.pkl"
    if os.path.exists(cache): return pickle.load(open(cache, "rb"))
    qn = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]; qs = set(qn)
    tm = read_tm(); cand = {q: {} for q in qn}
    for f in [SH + "/p8s_500000/dense_truth50k.tsv"] + [W + f"/phase1/truth5M/chunk{c}.tm04.tsv" for c in range(1, 15)]:
        for l in open(f):
            p = l.split("\t")
            if p[0] in qs and p[1] != p[0] and p[1].startswith("AF-"):
                v = float(p[4]); d = cand[p[0]]; d[p[1]] = max(v, d.get(p[1], -1))
    pool = {q: set(t for t, _ in sorted(cand[q].items(), key=lambda x: -x[1])[:5000]) for q in qn}
    fx = read_list(SH + "/fs_fixed/fs_exhinf_all.tsv", qs)
    for q in qn: pool[q] |= set(t for t in fx.get(q, [])[:1000] if t.startswith("AF-"))
    truth = {q: sorted(pool[q], key=lambda t: (-tm.get((q, t), (0, 0))[0], t))[:100] for q in qn}
    F = SH + "/fs_scale/fs_gpu_%s_all.tsv"
    lists = {k: read_list(f, qs) for k, f in (("This work", F % "tmr_dp3k"), ("Foldseek-GPU, 10,000 candidates", F % "ms10keinf"), ("Foldseek-GPU, default", F % "default"),
             ("zerop v2, 10,000 candidates", SH + "/v2/scale/v2_diag_r3d_k10k_all.tsv"), ("zerop v2, 1,000 candidates", SH + "/v2/scale/v2_diag_r3d_all.tsv"))}
    allv = {q: {t: tm.get((q, t), (0, 0)) for t in set(truth[q]) | set(t for L in lists.values() for t in L.get(q, [])[:1000])} for q in qn}
    r = (qn, truth, lists, allv); pickle.dump(r, open(cache, "wb")); return r


def codec():
    """original and decoded traces of SCOPe domains at three coding steps"""
    import common as C, render3d as R
    B = SH + "/h_codec/db/exact/raw.coords.bin"; Z = W + "/h_codec/bin/zcodec"; out = {}; want = ("d3gdfa_", "d1a04a2", "d12asa_")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as T:
        n, x, _ = C.read_coords_bin(B)
        for w in want: out["exact_" + w] = x[n.index(w)]
        for d, m in (("0.45", W + "/h_codec/models/v1_d0.45_afdb.zcm"), ("1.0", "/dev/shm/zp/m_1.0/model.zcm"), ("2.0", "/dev/shm/zp/m_2.0/model.zcm")):
            subprocess.run([Z, "encode", m, B, T + "/s", "--aa", "0", "--report", T + "/r"], check=True, capture_output=True); subprocess.run([Z, "decode", m, T + "/s", T + "/d.bin"], check=True, capture_output=True)
            n, y, _ = C.read_coords_bin(T + "/d.bin")
            for w in want:   # the codec returns its own frame; superpose on the original
                a, b = y[n.index(w)], out["exact_" + w]; r, t = R.kabsch(a, b); out[f"{d}_{w}"] = a @ r + t; print(d, w, len(a), "rmsd %.3f" % np.sqrt(((a @ r + t - b) ** 2).sum(1).mean()))
    np.savez_compressed("data/fig_codec.npz", **out)


def examples(k=3):
    """For every query: the neighbour (TM-score >= 0.7) that this work lists in the first 100 and Foldseek-GPU (coordinates, 10,000 candidates) ranks lowest. Shown: the k queries, from different
    SCOPe classes, with the largest gain in neighbours found in the first 100. Superposed with TM-align's rotation, recomputed here by weighted superposition of Foldseek's TM-align alignment."""
    qn, truth, lists, tm = main(); lab = dict(l.split() for l in open(DATA + "/prep/lookup.tsv")); A, F = lists["This work"], lists["Foldseek-GPU, 10,000 candidates"]; import msta, render3d as R
    gain = sorted(qn, key=lambda q: -(len(set(truth[q]) & set(A[q][:100])) - len(set(truth[q]) & set(F.get(q, [])[:100])))); used = set(); pick = []
    for q in gain:
        c = lab[q].split(".")[0]; rk = {t: i + 1 for i, t in enumerate(F.get(q, []))}; h = [(rk.get(t, 10 ** 6), t) for t in A[q][:100] if t in set(truth[q]) and tm[q][t][0] >= .7]
        if c in used or not h: continue
        used.add(c); r, t = max(h); pick.append((q, t, A[q].index(t) + 1, r, tm[q][t][0], len(set(truth[q]) & set(A[q][:100])), len(set(truth[q]) & set(F[q][:100]))))
        if len(pick) == k: break
    db = DATA + "/afdb50_sample/fsdb/afdb50"; want = {t for _, t, *_ in pick}; key = {}
    for l in open(db + ".lookup"):
        a, n, _ = l.split("\t", 2)
        if n in want: key[n] = int(a)
    ix = {}
    for s in ("", "_ca"):
        for l in open(db + s + ".index"):
            a, o, n = l.split("\t")
            if int(a) in key.values(): ix[s, int(a)] = int(o), int(n)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as T:
        fs = "/home/noahh/programs/foldseek/bin/foldseek"; out = {}; sk = {l.split("\t")[1].replace(".pdb", ""): l.split("\t")[0] for l in open(SH + "/fs_scope/db.lookup")}; E = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        open(T + "/p", "w").writelines(f"{sk[q]}\t{key[t]}\t0\t0\n" for q, t in sorted(((p[0], p[1]) for p in pick), key=lambda x: int(sk[x[0]])))
        for c in (["tsv2db", T + "/p", T + "/pref", "--output-dbtype", "7"], ["tmalign", SH + "/fs_scope/db", db, T + "/pref", T + "/a", "--tmalign-fast", "0", "-a", "1"], ["convertalis", SH + "/fs_scope/db", db, T + "/a", T + "/o", "--format-output", "query,target,qstart,tstart,qaln,taln,fident"]): subprocess.run([fs, *c, "-v", "1"], check=True, env=E)
        al = {(p[0].replace(".pdb", ""), p[1]): p for p in (l.rstrip("\n").split("\t") for l in open(T + "/o"))}; meta = []
        for i, (q, t, a, f, s, na, nf) in enumerate(pick):
            p = al[q, t]; x, _ = R.read_pdb_ca(DATA + "/scop/pdb/" + q)
            with open(db, "rb") as h: o, n = ix["", key[t]]; h.seek(o); L = len(h.read(n).split(b"\n")[0].strip(b"\0"))
            with open(db + "_ca", "rb") as h: o, n = ix["_ca", key[t]]; h.seek(o); y = np.array(msta.decode_ca(h.read(n), L)).reshape(-1, 3)
            u, v, I, J = int(p[2]) - 1, int(p[3]) - 1, [], []
            for g, e in zip(p[4], p[5]):
                if g != "-" and e != "-": I.append(u); J.append(v)
                u += g != "-"; v += e != "-"
            I, J = np.array(I), np.array(J); d0 = 1.24 * (len(x) - 15) ** (1 / 3) - 1.8; w = np.ones(len(I))
            for _ in range(30): r, tr = R.kabsch(y[J], x[I], w); d = np.linalg.norm(y[J] @ r + tr - x[I], axis=1); w = 1 / (1 + (d / d0) ** 2) ** 2
            out[f"q{i}"], out[f"t{i}"], out[f"m{i}"] = x.astype(np.float32), (y @ r + tr).astype(np.float32), J; got = (1 / (1 + (d / d0) ** 2)).sum() / len(x)
            meta.append(dict(query=q, scop=lab[q], target=t, rank_this_work=a, rank_foldseek=None if f == 10 ** 6 else f, tm=round(s, 3), tm_shown=round(float(got), 3), identity=float(p[6]), length_query=len(x), length_hit=L, neighbours_this_work=na, neighbours_foldseek=nf)); print(meta[-1])
    np.savez_compressed("data/fig_examples.npz", **out); json.dump(meta, open("data/fig_examples.json", "w"), indent=1)


def short():
    """Table 1 of the paper: the configurations named in the text"""
    m, l = ({r["method"]: r for r in csv.DictReader(open(f"data/{f}.csv"))} for f in ("nm_main", "nm_lists")); w = csv.writer(open("data/nm_main_short.csv", "w"))
    w.writerow(["method", "B/residue", "TB at 1 billion", "ms/query", "P@100", "P@1,000", "neighbours in first 100", "neighbours in first 1,000"])
    for k in ("this work", "this work, family ranking", "Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", "Foldseek-GPU, --max-seqs 10000 -e inf", "Foldseek-GPU, default", "zerop v2, GPU + 3D, 10,000 candidates", "zerop v2, GPU + 3D, 1,000 candidates"):
        w.writerow([k, *(m[k][c] for c in ("disk B/residue", "disk TB at 1 billion", "ms/query at 7.5 M")), *(l[k][c] for c in ("P@100", "P@1000", "neighbours in top 100", "neighbours in top 1,000"))])


if __name__ == "__main__" and len(sys.argv) > 1:
    for f in sys.argv[1:]: globals()[f]()
elif __name__ == "__main__":
    qn, truth, lists, tm = main()
    K = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]
    got = {}
    with open("data/fig_recall_curve.csv", "w") as f:
        w = csv.writer(f); w.writerow(["method", "k", "share of 100 nearest neighbours", "precision"])
        for m, L in lists.items():
            for k in K:
                # the list position counts all entries, as in Table 1
                rec = np.mean([len(set(truth[q]) & set(L.get(q, [])[:k])) / 100 for q in qn])
                pr = np.mean([sum(tm[q].get(t, (0, 0))[0] >= .5 for t in L.get(q, [])[:k]) / k for q in qn])
                w.writerow([m, k, f"{rec:.4f}", f"{pr:.4f}"])
                if k in (100, 1000): got[(m, k)] = (round(rec, 3), round(pr, 3))
    REC = {"This work": "this work", "Foldseek-GPU, 10,000 candidates": "Foldseek-GPU, --max-seqs 10000 -e inf", "Foldseek-GPU, default": "Foldseek-GPU, default",
           "zerop v2, 10,000 candidates": "zerop v2, GPU + 3D, 10,000 candidates", "zerop v2, 1,000 candidates": "zerop v2, GPU + 3D, 1,000 candidates"}
    T = {r["method"]: r for r in csv.DictReader(open("data/nm_lists.csv"))}
    for m, r in REC.items():   # the curves must pass through the values of the tables
        for k, a, b in ((100, "neighbours in top 100", "P@100"), (1000, "neighbours in top 1,000", "P@1000")):
            want = (float(T[r][a]), float(T[r][b])); print(m, k, got[(m, k)], "table", want); assert max(abs(x - y) for x, y in zip(got[(m, k)], want)) < .0025, m
    with open("data/fig_perquery.csv", "w") as f:
        w = csv.writer(f); w.writerow(["query"] + [f"{a}: {m}" for m in lists for a in ("neighbours in first 100", "precision at 1,000")])
        for q in qn:
            w.writerow([q] + [x for m, L in lists.items() for x in (len(set(truth[q]) & set(L.get(q, [])[:100])) / 100, sum(tm[q].get(t, (0, 0))[0] >= .5 for t in L.get(q, [])[:1000]) / 1000)])
