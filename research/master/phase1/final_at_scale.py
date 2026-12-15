"""End-to-end recall at scale: Stage-1 shortlist of size K (phase-1c dump: 300 TEST queries, SCOPe40 + AFDB subset),
then 0p's alignment + 3D rescoring score for every shortlisted pair, final ranking by that score; recall of exclusive
SCOPe positives in the top B of the final list. Pair scores do not depend on the database: SCOPe pairs from the
exhaustive SCOPe run (top 1000 per query kept; a SCOPe pair outside it cannot enter the final top 1000 at scale),
AFDB pairs from the phase-1c alignment of the same dump (no gate, same flags).
usage: final_at_scale.py DUMP_TAG [...]   (e.g. t0@500000 sum0.5+csls@500000) -> contam/final_<tag>.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
B = "/home/noahh/frontier_testbed/zerop_master/phase1/contam/"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
names = V.scope_names(); nidx = {n: i for i, n in enumerate(names)}
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(x.split(".")[:3]) for x in fam]); fold = np.array([".".join(x.split(".")[:2]) for x in fam])
uni = set(open("/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_all.txt").read().split()); inu = np.array([n in uni for n in names])
dense = {}
for l in open("/dev/shm/zerop_master/runs/up_gpu_all_dense_r3d1_aa1.4.tsv"):
    p = l.split("\t"); dense[(p[0], p[1])] = float(p[2])
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
for tag in sys.argv[1:]:
    z = np.load(B + f"dump.{tag}.npz"); qsel, top = z["qsel"], z["top"]
    want = set(int(keys[r]) for r in np.unique(top[top >= 0])); k2n = {}
    for l in open(D + "/fsdb/afdb50.lookup"):
        k, n, _ = l.split("\t")
        if int(k) in want: k2n[int(k)] = n
    ah = {}
    for l in open(f"/dev/shm/zerop_master/p1c/dump.{tag}_hits.tsv"):
        p = l.split("\t"); ah[(p[0], p[1])] = float(p[2])
    out = {"tag": tag, "n_queries": int(len(qsel)), "B": [100, 300, 1000], "by_K": {}}
    for K in (1000, 2000, 5000):
        if K > top.shape[1]: continue
        rec = {lv: [] for lv in ("family", "superfamily", "fold")}
        for qi, q in enumerate(qsel):
            qn = names[q]; sc = []; isp = []
            for r in top[qi, :K]:
                if r >= 0: sc.append(ah.get((qn, k2n[int(keys[r])]), -1e9)); isp.append(None)
                else:
                    t = -1 - r; sc.append(dense.get((qn, names[t]), -1e9)); isp.append(t)
            o = np.argsort(-np.array(sc), kind="stable")
            for lv in rec:
                if lv == "family": pos = (fam == fam[q])
                elif lv == "superfamily": pos = (sf == sf[q]) & (fam != fam[q])
                else: pos = (fold == fold[q]) & (sf != sf[q])
                pos &= inu; pos[q] = False; n = pos.sum()
                if not n: continue
                f = np.array([isp[j] is not None and pos[isp[j]] for j in o]); cs = np.cumsum(f)
                rec[lv].append([cs[min(b, len(cs)) - 1] / n for b in out["B"]])
        out["by_K"][K] = {lv: np.mean(v, 0).tolist() for lv, v in rec.items()}
        print(tag, "K", K, {lv: [round(x, 3) for x in v] for lv, v in out["by_K"][K].items()}, flush=True)
    json.dump(out, open(B + f"final_{tag}.json", "w"), indent=1)
