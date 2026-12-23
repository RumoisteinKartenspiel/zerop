"""E24: 3D rescoring of the coordinate-free Foldseek-GPU hits on the coarse trace. Set A and held-out set B: precision and neighbours (paired, 10,000 bootstrap samples of folds), and SCOPe superfamily
members (labels, independent of TM-score) in the first 1,000. -> e_review/nm/e24/eval.json"""
import sys, json, numpy as np; W = "/home/noahh/frontier_testbed/zerop_master"; sys.path.insert(0, W + "/phase1"); import e_tm as E, vecs as V
SH = E.SH; X = SH + "/e24/"; tm = E.load_cache(); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); names = V.scope_names(); res = {}
sf = {}; [sf.setdefault(".".join(lab[n].split(".")[:3]), []).append(n) for n in names]
def go(S, qn, L, new, base):
    qs = set(qn); fold = [".".join(lab[q].split(".")[:2]) for q in qn]; fu = sorted(set(fold)); fi = np.array([fu.index(f) for f in fold]); rng = np.random.default_rng(0)
    w = np.stack([np.bincount(x, minlength=len(fu)) for x in rng.integers(0, len(fu), (10000, len(fu)))])[:, fi].astype(float); M = {}
    mem = {q: {n for n in sf[".".join(lab[q].split(".")[:3])] if lab[n] != lab[q]} for q in qn}; has = np.array([len(mem[q]) > 0 for q in qn])
    for m, l in L.items():
        g = {q: np.array([tm.get((q, t), (0, 0))[0] >= .5 for t in l.get(q, [])[:1000]]) for q in qn}
        M[m] = {"P@100": np.array([g[q][:100].sum() / 100 for q in qn]), "P@1000": np.array([g[q].sum() / 1000 for q in qn]), "sf@1000": np.array([len(mem[q] & set(l.get(q, [])[:1000])) / max(1, len(mem[q])) for q in qn]), "sf@100": np.array([len(mem[q] & set(l.get(q, [])[:100])) / max(1, len(mem[q])) for q in qn])}
        res.setdefault(S, {})[m] = {k: float((v[has] if k[0] == "s" else v).mean()) for k, v in M[m].items()}
        print(S, "%-28s" % m, {k: round(v, 3) for k, v in res[S][m].items()}, flush=True)
    for b in base:
        for k in M[new]:
            u = has.astype(float) if k[0] == "s" else np.ones(len(qn)); d = M[new][k] - M[b][k]; bc = (w * u * d).sum(1) / np.maximum((w * u).sum(1), 1); r = [float((u * d).sum() / u.sum())] + [float(x) for x in np.percentile(bc, [2.5, 97.5])]
            res[S][f"{new} - {b} {k}"] = r; print("   ", new, "-", b, k, [round(x, 3) for x in r], flush=True)
qA = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]]; qB = open(SH + "/p1hb/queries.names").read().split()
f = lambda p, q: E.read_list(p if isinstance(p, list) else [p], True, set(q)); F = SH + "/fs_scale/fs_gpu_%s_all.tsv"; B = SH + "/hb75/fs/fsgpu_%s_B75.tsv"; import glob
e15 = glob.glob(SH + "/*/*gp10k@all_K10000_swn_r3d3000_scope.r3d.tsv"); e15 = [x for x in e15 if "dump50k.gp10k" in x]; print(e15)
LA = {n: f(F % k, qA) for n, k in (("rescored", "tmr_dp3k"), ("rescored fast", "tmr_fast"), ("rescored all", "tmr_dp10k"), ("noca", "noca_ms10keinf"), ("ca", "ms10keinf"), ("default", "default"), ("TM-align", "rr10kQ"))}; LA["family"] = f(F % "tmr_family", qA); LA["exact"] = f(X + "A_exact.tsv", qA); LA["v2"] = f(SH + "/v2/scale/v2_diag_r3d_all.tsv", qA)
LA["features"] = E.read_list([e15[0], e15[0].replace("_scope.", "_afdb.")], False, set(qA)) if e15 else {}
go("A", qA, LA, "rescored", ["noca", "ca", "default", "v2", "features", "exact", "TM-align"]); go("A", qA, LA, "family", ["noca", "ca", "default", "v2"])
LB = {n: f(B % k, qB) for n, k in (("rescored", "tmr_dp3k"), ("rescored fast", "tmr_fast"), ("rescored all", "tmr_dp10k"), ("noca", "noca_ms10keinf"), ("ca", "ms10keinf"), ("default", "default"))}; LB["family"] = f(B % "tmr_family", qB); LB["v2"] = f(SH + "/hb75/v2/v2_diag_r3d_B75.tsv", qB)
go("B", qB, LB, "rescored", ["noca", "ca", "default", "v2"]); go("B", qB, LB, "family", ["noca", "ca", "default", "v2"]); json.dump(res, open(W + "/e_review/nm/e24/eval.json", "w"), indent=1)
