"""Scores of the held-out test (FROZEN_2027-01-02.md). usage: l21_eval.py scope | scale"""
import sys, subprocess, numpy as np
D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; R = D + "test/"; FS = "/home/noahh/frontier_testbed/ram_backup/zerop_master/"; lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); rows = sorted((int(i), n) for i, n in np.load(B + "rows.npy", allow_pickle=True)); nm = [n for _, n in rows]; pos = {n: k for k, n in enumerate(nm)}; C = np.array([lab[n] for n in nm]); u = lambda k: np.unique(np.array([c.rsplit(".", k)[0] if k else c for c in C]), return_inverse=True)[1]; fam, sf, fold = u(0), u(1), u(2)
T = np.dtype([("q", "<u4"), ("t", "<u4"), ("s", "<f4"), ("a", "<f4"), ("b", "<f4"), ("l1", "<f4"), ("l2", "<f4"), ("n1", "<u2"), ("n2", "<u2")]); F = lambda a: np.sqrt(np.maximum(a["s"], 0)) * ((a["a"] + a["b"]) / 2) ** .75 * a["a"] ** .25 * np.sqrt(np.maximum(a["l2"], 0)); r = np.random.default_rng(0); c_ = lambda s: s.replace(".pdb", "")
def rel(k): me = np.arange(len(C)) != k; return [(fam == fam[k]) & me, (sf == sf[k]) & (fam != fam[k]), (fold == fold[k]) & (sf != sf[k])]
def report(A, Q, heads):
    f = np.array([fold[pos[q]] for q in Q]); U, fi = np.unique(f, return_inverse=True); W = np.array([np.bincount(r.integers(len(U), size=len(U)), minlength=len(U)) for _ in range(2000)])[:, fi].astype(np.float32); o = A["ours"]; print("queries", len(Q), "folds", len(U))
    for n, x in A.items():
        print(n)
        for j, h in enumerate(heads):
            ok = ~np.isnan(x[:, j]); d = (o - x)[ok, j].astype(np.float32); w = W[:, ok]; b = (w @ d) / w.sum(1); print(f"   {h:32s} {x[ok, j].mean():.3f}" + ("" if n == "ours" else "   ours minus this %+.3f [%+.3f, %+.3f]" % (d.mean(), *np.nanquantile(b, [.025, .975]))), flush=True)
L3 = ("family", "superfamily", "fold")
if sys.argv[1] == "scope":
    Q = [l.strip() for l in open(D + "test.names")]; qi = {q: z for z, q in enumerate(Q)}; n = len(nm)
    def roc(S, z):   # ties count against the method
        k = pos[Q[z]]; s = S.copy(); s[k] = -np.inf; f = np.sort(s[fold != fold[k]])[::-1]; return [((s[t] > f[x]) & (s[t] > -1e8)).mean() if t.any() else np.nan for x in (0, 4) for t in rel(k)]
    def laln(f):
        a = np.memmap(R + f, T, "r"); assert len(a) == len(Q) * (n - 1); O = np.empty((len(Q), 6))
        for z in range(len(Q)): w = np.array(a[z * (n - 1):(z + 1) * (n - 1)]); S = np.zeros(n); S[w["t"]] = F(w); O[z] = roc(S, z)
        return O
    O = laln("test.laln")
    if "ablation" in sys.argv: report({"ours": O, "without learned letters": laln("test.wl0.laln")}, Q, [f"before {x} false hit: {y}" for x in ("1st", "5th") for y in L3]); sys.exit()
    def text(lines, key):
        V = np.full((len(Q), n), -1e9, np.float32)
        for l in lines:
            p = l.split("\t"); z = qi.get(c_(p[0])); t = pos.get(c_(p[1]))
            if z is not None and t is not None: V[z, t] = max(V[z, t], key(p))
        return np.array([roc(V[z].astype(float), z) for z in range(len(Q))])
    A = {"ours": O, "zerop v2": text(open(R + "v2_test.tsv"), lambda p: float(p[2]))}; h = subprocess.Popen(["zstd", "-dc", FS + "fs_scope/fsgpu_maxall_einf_scope.tsv.zst"], stdout=subprocess.PIPE, text=True); hd = sys.argv[2] if len(sys.argv) > 2 else "2"; A["Foldseek-GPU, all pairs, -e inf"] = text(h.stdout, lambda p: float(p[int(hd)])); report(A, Q, [f"before {x} false hit: {y}" for x in ("1st", "5th") for y in L3])
else:
    Q = [l.strip() for l in open(D + "q300.names")]; rid = {i: n for i, n in rows}; gid = {n: i for i, n in rows}; RL = {q: [{nm[i] for i in np.flatnonzero(t)} for t in rel(pos[q])] for q in Q}; K = (100, 1000)
    def rec(L): return np.array([[len(set(L.get(q, [])[:k]) & s) / len(s) if s else np.nan for k in K for s in RL[q]] for q in Q])
    a = np.fromfile(R + "q300.laln", T); a = a[np.argsort(a["q"], kind="stable")]; v = F(a); O = {}; Z = {}
    sc = np.fromfile(R + "q300.out", dtype=[("i", "<u4"), ("s", "<f4")]).reshape(len(Q), -1)
    for z, q in enumerate(Q): lo, hi = np.searchsorted(a["q"], [gid[q], gid[q] + 1]); O[q] = [rid.get(t, "") for t in a["t"][lo:hi][np.argsort(-v[lo:hi], kind="stable")].tolist()]; Z[q] = [rid.get(t, "") for t in sc["i"][z].tolist() if t != gid[q]]
    def text(f, key):
        H = {q: [] for q in Q}
        for l in open(f):
            p = l.split("\t"); q, t = c_(p[0]), c_(p[1])
            if q in H and t != q: H[q].append((-key(p), t if t in pos else ""))
        return {q: [t for _, t in sorted(x, key=lambda y: y[0])] for q, x in H.items()}
    if "ablation" in sys.argv:
        a = np.fromfile(R + "q300.wl0.laln", T); a = a[np.argsort(a["q"], kind="stable")]; v = F(a); W0 = {}
        for q in Q: lo, hi = np.searchsorted(a["q"], [gid[q], gid[q] + 1]); W0[q] = [rid.get(t, "") for t in a["t"][lo:hi][np.argsort(-v[lo:hi], kind="stable")].tolist()]
        report({"ours": rec(O), "without learned letters": rec(W0)}, Q, [f"first {k}: {y}" for k in K for y in L3]); sys.exit()
    V = text(D + "v2/joint_test_10000.tsv", lambda p: float(p[2])); G = text(FS + "fs_scale/fs_gpu_ms10keinf_all.tsv", lambda p: float(p[int(sys.argv[2]) if len(sys.argv) > 2 else 2])); report({"ours": rec(O), "zerop v2": rec(V), "Foldseek-GPU, 10,000 candidates": rec(G)}, Q, [f"first {k}: {y}" for k in K for y in L3])
    al = lambda L: [np.nanmean([len(set(L.get(q, [])) & RL[q][j]) / len(RL[q][j]) if RL[q][j] else np.nan for q in Q]) for j in range(3)]; print("all 10,000 candidates: ours %.3f %.3f %.3f" % tuple(al(Z)), "| zerop v2 %.3f %.3f %.3f" % tuple(al(V)), "| Foldseek-GPU %.3f %.3f %.3f" % tuple(al(G)))
