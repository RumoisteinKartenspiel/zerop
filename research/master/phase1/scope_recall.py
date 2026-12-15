"""Phase 1a: Stage-1 representations on SCOPe40 alone (11,202 targets), TEST-fold queries. Recall of exclusive
family / superfamily / fold positives in the top-K shortlist, K in BUDGETS. Fitted parts on DEV folds only.
Writes phase1/scope_recall.json and caches vectors in /dev/shm/zerop_master/p1/."""
import json, sys, time, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecs as V

BUDGETS = [100, 300, 1000, 2000, 5000]
C = "/dev/shm/zerop_master/p1"; os.makedirs(C, exist_ok=True)
names = V.scope_names(); N = len(names); dev = V.scope_split()
isdev = np.array([n in dev for n in names])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(lab[n].split(".")[:3]) for n in names])
fold = np.array([".".join(lab[n].split(".")[:2]) for n in names])
test_idx = np.where(~isdev)[0]

t0 = V.scope_tier0(names)
if os.path.exists(C + "/z3_scope.npy"):
    z3 = np.load(C + "/z3_scope.npy"); zm = V.Z3Model.load(C + "/z3model.npz")
else:
    ss = V.scope_3di(names)
    zm = V.Z3Model().fit([s for s, d in zip(ss, isdev) if d]); zm.save(C + "/z3model.npz")
    z3 = zm.transform(ss); np.save(C + "/z3_scope.npy", z3)


def csls_rt(S_db, k=200):
    """r_t = mean of the k largest similarities of t to other DB entries (S_db: N x N, diagonal excluded)."""
    S = S_db.copy(); np.fill_diagonal(S, -np.inf)
    part = np.partition(S, -k, axis=1)[:, -k:]
    return part.mean(1)


def recall(S, qidx, budgets=BUDGETS):
    """S: (len(qidx), N) scores; self excluded. Returns dict level->list of macro recall per budget."""
    S = S.copy(); S[np.arange(len(qidx)), qidx] = -np.inf
    order = np.argsort(-S, axis=1)[:, :max(budgets)]
    out = {}
    for lv in ("family", "superfamily", "fold"):
        rec = {b: [] for b in budgets}
        for r, q in enumerate(qidx):
            if lv == "family": pos = (fam == fam[q])
            elif lv == "superfamily": pos = (sf == sf[q]) & (fam != fam[q])
            else: pos = (fold == fold[q]) & (sf != sf[q])
            pos[q] = False; npos = pos.sum()
            if npos == 0: continue
            hitpos = pos[order[r]]
            cs = np.cumsum(hitpos)
            for b in budgets: rec[b].append(cs[b - 1] / npos)
        out[lv] = [float(np.mean(rec[b])) for b in budgets]
    return out


res = {}
def run(name, Q, D, csls=0.0, k=200):
    S = Q @ D.T if Q is not None else None
    if csls:
        rt = csls_rt(D @ D.T, k); S = S - csls * rt[None, :]
    r = recall(S[test_idx], test_idx); res[name] = r
    print(name, {lv: ["%.3f" % x for x in v] for lv, v in r.items()}, flush=True)

for w in (0.5, 1.0):
    pass
run("t0", t0, t0)
run("t0+csls", t0, t0, 0.5)
run("z3", z3, z3)
for w in (0.5, 1.0):
    s = np.hstack([t0, np.sqrt(w) * z3]).astype(np.float32)
    run(f"sum{w}", s, s); run(f"sum{w}+csls", s, s, 0.5)
# sign bits of the summed vector (ITQ fitted on DEV), asymmetric (float query projection vs bits) and symmetric
s = np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float32)
for nb in (256, 512):
    itq = V.ITQ(nb).fit(s[isdev]); P = itq.project(s); Bt = np.where(P > 0, 1.0, -1.0).astype(np.float32)
    Pq = V.l2(P)
    run(f"sum0.5-itq{nb}-asym", Pq, Bt / np.sqrt(nb)); run(f"sum0.5-itq{nb}-asym+csls", Pq, Bt / np.sqrt(nb), 0.5)
    run(f"sum0.5-itq{nb}-sym", Bt / np.sqrt(nb), Bt / np.sqrt(nb))
json.dump({"budgets": BUDGETS, "n_test_queries": int(len(test_idx)), "results": res}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scope_recall.json"), "w"), indent=1)
