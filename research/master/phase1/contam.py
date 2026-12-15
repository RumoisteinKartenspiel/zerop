"""Phase 1c: how many AFDB "distractors" in a Stage-1 shortlist are in fact homologs of the query?
Input: a top-list dump of scale_recall.py (--dump-top), i.e. for a fixed random subset of TEST queries the top-K over
SCOPe40 + AFDB (AFDB rows >= 0, SCOPe entries as -1 - index). Steps (rerunnable, outputs on the RAM disk):
  1. mini 0PDBv4 DB of the AFDB entries in the lists (zerop_compact expand of the AFDB store) and a query DB of the
     selected SCOPe queries (expand of the SCOPe store);
  2. 0p alignment + 3D rescoring of every (query, AFDB entry) pair in the lists (zerop_fe_gpu --cands-tsv, rescore3d);
  3. an AFDB entry counts as a likely homolog if its TM-score (normalised by the shorter chain, engine column 5)
     is >= 0.5 (same-fold level); recall@K is recomputed with likely homologs removed from the ranking
     (they neither help nor hurt), next to the plain recall.
usage: contam.py DUMP.npz OUT_JSON   (needs GPU: run as a queue job)"""
import sys, os, json, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecs as V
dump, out = sys.argv[1:3]
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"; S = "/dev/shm/zerop_master/p1c"; os.makedirs(S, exist_ok=True)
env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="16", TMPDIR="/dev/shm/zerop_master/tmp")
z = np.load(dump); qsel, top = z["qsel"], z["top"]
names = V.scope_names()
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
tag = os.path.basename(dump).replace(".npz", "")
# AFDB names by row (index order of the store = key order)
afdb_rows = np.unique(top[top >= 0])
key2name = {}
want = set(int(keys[r]) for r in afdb_rows)
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: key2name[int(k)] = n
if not os.path.exists(f"{S}/{tag}_afdb.meta"):
    np.savetxt(f"{S}/{tag}_afdb_ids.txt", afdb_rows, fmt="%d")
    subprocess.run([f"{W}/bin_fe/zerop_compact_v1", "expand", D + "/zc/afdb", T + "/tier0_proj.f32", f"{S}/{tag}_afdb_ids.txt", f"{S}/{tag}_afdb"], env=env, check=True)
# SCOPe store order = fs_scope lookup order
look = [l.split("\t")[1].replace(".pdb", "") for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")]
lpos = {n: i for i, n in enumerate(look)}
qnames = [names[q] for q in qsel]
if not os.path.exists(f"{S}/{tag}_q.meta"):
    np.savetxt(f"{S}/{tag}_q_ids.txt", sorted(lpos[n] for n in qnames), fmt="%d")
    subprocess.run([f"{W}/bin_fe/zerop_compact_v1", "expand", "/dev/shm/zerop_master/zc_scope/scope", T + "/tier0_proj.f32", f"{S}/{tag}_q_ids.txt", f"{S}/{tag}_q"], env=env, check=True)
cands = f"{S}/{tag}_cands.tsv"
with open(cands, "w") as f:
    for qi, qn in enumerate(qnames):
        for r in top[qi]:
            if r >= 0: f.write(f"{qn}\t{key2name[int(keys[r])]}\n")
hits = f"{S}/{tag}_hits.tsv"
if not os.path.exists(hits):
    K = int(top.shape[1])
    cmd = [f"{W}/bin_fe/zerop_fe_gpu_v4", "search", f"{S}/{tag}_q", f"{S}/{tag}_afdb", hits, "--cands-tsv", cands, "--topk", str(K),
           "--max-out", str(K), "--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0",
           "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1", "--no-exclude-self"]
    subprocess.run(cmd, check=True, env=dict(os.environ))
tm = {}
for l in open(hits):
    p = l.rstrip("\n").split("\t"); tm[(p[0], p[1])] = float(p[4])
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(lab[n].split(".")[:3]) for n in names]); fold = np.array([".".join(lab[n].split(".")[:2]) for n in names])
BUD = [100, 300, 1000, 2000, 5000]; BUD = [b for b in BUD if b <= top.shape[1]]
res = {"tag": tag, "n_queries": len(qsel), "budgets": BUD}
for thr in (0.5, 0.6):
    plain = {lv: {b: [] for b in BUD} for lv in ("family", "superfamily", "fold")}; corr = {lv: {b: [] for b in BUD} for lv in plain}
    frac = []
    for qi, q in enumerate(qsel):
        row = top[qi]; qn = names[q]
        hom = np.array([r >= 0 and tm.get((qn, key2name[int(keys[r])]), 0.0) >= thr for r in row])
        frac.append(hom[:1000].sum() / max((row[:1000] >= 0).sum(), 1))
        sc = np.where(row < 0, -1 - row, -1)
        for lv in plain:
            if lv == "family": pos = fam == fam[q]
            elif lv == "superfamily": pos = (sf == sf[q]) & (fam != fam[q])
            else: pos = (fold == fold[q]) & (sf != sf[q])
            pos[q] = False; n = pos.sum()
            if n == 0: continue
            isp = np.array([s >= 0 and pos[s] for s in sc])
            cs = np.cumsum(isp); cs2 = np.cumsum(isp[~hom])
            for b in BUD:
                plain[lv][b].append(cs[b - 1] / n); corr[lv][b].append(cs2[min(b, len(cs2)) - 1] / n)
    res[f"tm{thr}"] = {"frac_afdb_in_top1000_likely_homolog": float(np.mean(frac)),
                       "plain": {lv: [float(np.mean(v[b])) for b in BUD] for lv, v in plain.items()},
                       "homologs_removed": {lv: [float(np.mean(v[b])) for b in BUD] for lv, v in corr.items()}}
    print(thr, res[f"tm{thr}"], flush=True)
json.dump(res, open(out, "w"), indent=1)
