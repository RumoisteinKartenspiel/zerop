"""Phase 1 direction (3): several 3Di vectors per target (windows of 120 residues, stride 60, for L > 160) with
max-pooling of the 3Di cosine, next to the global vector. Score = cos(t0) + 0.5 * max(z3 cosines) - 0.5 r_t
(r_t as in scale_recall: mean of the 5 largest similarities of the global summed vector to a 20,000-entry sample).
300 phase-1c TEST queries, SCOPe40 + 0.5 M AFDB (same subset). Writes recall (labelled) and the top-5000 lists
(for the structure-truth metric). t0 has no per-window version (it needs the featurizer), so only the 3Di part is
multi-vector: a partial test of the idea. usage: multivec.py OUT_PREFIX [WIN STRIDE]"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
NSUB = int(os.environ.get("MV_N", "500000"))   # nested AFDB subset size (same ranking as scale_recall)
out = sys.argv[1]; WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 120; STR = int(sys.argv[3]) if len(sys.argv) > 3 else 60
D = "/home/noahh/frontier_testbed/data/afdb50_sample"; W = "/home/noahh/frontier_testbed/zerop_master"
M = V.Z3Model.load(W + "/phase1/z3model_dev.npz")
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
with np.errstate(over="ignore"):
    sel = np.sort(np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))[:NSUB])
names = V.scope_names(); NS = len(names)
ss_s = V.scope_3di(names)
idx = {}
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split(); idx[int(k)] = (int(o), int(s_))
mm = np.memmap(D + "/fsdb/afdb50_ss", np.uint8, "r")
ss_a = [bytes(mm[idx[int(keys[r])][0]: idx[int(keys[r])][0] + idx[int(keys[r])][1] - 2]).decode() for r in sel]
seqs = ss_s + ss_a                                   # DB entries: SCOPe (names order) then AFDB (sel order)
win_owner, win_seq = [], []
for i, s in enumerate(seqs):
    if len(s) > WIN + 40:
        for a in range(0, len(s) - WIN + 1, STR): win_owner.append(i); win_seq.append(s[a:a + WIN])
        if (len(s) - WIN) % STR: win_owner.append(i); win_seq.append(s[-WIN:])
win_owner = np.array(win_owner)
zw = np.concatenate([M.transform(win_seq[i:i + 200000]) for i in range(0, len(win_seq), 200000)])  # chunked: raw features are 8000-D   # single process (BLAS threads from OMP_NUM_THREADS), stays within the thread budget; print("windows", len(win_seq), flush=True)
zg = np.vstack([np.load("/dev/shm/zerop_master/p1/z3_scope.npy").astype(np.float32), V.l2(np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")[sel].astype(np.float32))])
t0 = np.vstack([V.l2(V.scope_tier0(names).astype(np.float32)), V.l2(np.asarray(np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(-1, 512)[sel], np.float32))])
X = np.hstack([t0, np.sqrt(0.5) * zg]).astype(np.float32)
ref = X[np.random.default_rng(0).choice(len(X), 20000, replace=False)]
rt = np.empty(len(X), np.float32)
for i in range(0, len(X), 8192):
    S = X[i:i + 8192] @ ref.T; rt[i:i + 8192] = np.sort(np.partition(S, -6, axis=1)[:, -6:], axis=1)[:, :-1].mean(1)
qsel = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(x.split(".")[:3]) for x in fam]); fold = np.array([".".join(x.split(".")[:2]) for x in fam])
B = [100, 300, 1000, 5000]; res = {}; tops = {}
for mode in ("global", "multi"):
    rec = {k: [] for k in ("family", "superfamily", "fold")}; T = np.zeros((len(qsel), 5000), np.int64)
    for qi, q in enumerate(qsel):
        c0 = t0 @ t0[q]; cz = zg @ zg[q]
        if mode == "multi":
            cw = zw @ zg[q]; np.maximum.at(cz, win_owner, cw)
        s = c0 + 0.5 * cz - 0.5 * rt; s[q] = -np.inf
        o = np.argpartition(-s, 5000)[:5000]; o = o[np.argsort(-s[o])]; T[qi] = o
        for k in rec:
            if k == "family": pos = fam == fam[q]
            elif k == "superfamily": pos = (sf == sf[q]) & (fam != fam[q])
            else: pos = (fold == fold[q]) & (sf != sf[q])
            pos[q] = False; n = pos.sum()
            if not n: continue
            isp = np.zeros(len(o), bool); m_ = o < NS; isp[m_] = pos[o[m_]]
            cs = np.cumsum(isp); rec[k].append([cs[b - 1] / n for b in B])
    res[mode] = {k: np.mean(v, 0).tolist() for k, v in rec.items()}; tops[mode] = T
    print(mode, {k: [round(x, 3) for x in v] for k, v in res[mode].items()}, flush=True)
gid = lambda T: np.where(T < NS, -1 - T, sel[np.maximum(T - NS, 0)])   # same id convention as the phase-1c dumps
np.savez(out + "_tops.npz", qsel=qsel, global_top=gid(tops["global"]), multi_top=gid(tops["multi"]))
json.dump({"budgets": B, "window": WIN, "stride": STR, "n_afdb": NSUB, "n_windows": int(len(win_seq)), "recall": res}, open(out + ".json", "w"), indent=1)
