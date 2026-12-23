import sys, numpy as np; W = "/home/noahh/frontier_testbed/zerop_master"; sys.path.insert(0, W + "/phase1"); import e_tm as E, vecs as V
S = sys.argv[1]; tm = E.load_cache(); names = V.scope_names(); lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
qn = [names[q] for q in np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]] if S == "A" else open(E.SH + "/p1hb/queries.names").read().split(); sf = {}; [sf.setdefault(".".join(lab[n].split(".")[:3]), []).append(n) for n in names]
mem = {q: {n for n in sf[".".join(lab[q].split(".")[:3])] if lab[n] != lab[q]} for q in qn}
for m in sys.argv[2:]:
    L = E.read_list([f"{E.SH}/e24/m{S}.{m}.tsv"], True, set(qn)); un = sum((q, t) not in tm for q in qn for t in L[q]); c = lambda i, k: np.mean([sum(tm.get((q, t), (0, 0))[i] >= .5 for t in L[q][:k]) / k for q in qn])
    r = lambda k: np.mean([len(mem[q] & set(L[q][:k])) / len(mem[q]) for q in qn if mem[q]]); print(S, "%-5s" % m, "P@100 %.3f P@1000 %.3f  target-normalised P@1000 %.3f  superfamily@100 %.3f @1000 %.3f  unassessed %d" % (c(0, 100), c(0, 1000), c(1, 1000), r(100), r(1000), un), flush=True)
