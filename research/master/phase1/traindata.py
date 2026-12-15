"""Phase 1 direction (2), step 1: structure-labelled training pairs that involve no SCOPe entry.
AFDB entries outside the nested 5 M evaluation subset (splitmix rank >= 5 M): a 300k-entry training DB and 4,000
training queries (disjoint). For each query: Stage-1 (sum + CSLS) top 600 + 400 random DB entries, all aligned and
3D-rescored by 0p (no gate). Label = TM (shorter chain). Output: npz with (query row, target row, TM, SW score).
usage: traindata.py OUT.npz   (GPU: queue job)"""
import sys, os, json, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
out = sys.argv[1]
NQ = int(os.environ.get("TD_NQ", "4000")); SFX = "" if NQ == 4000 else f"_{NQ}"   # number of training queries
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"
S = "/dev/shm/zerop_master/p1i"; os.makedirs(S, exist_ok=True)
env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="16", TMPDIR="/dev/shm/zerop_master/tmp")
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
with np.errstate(over="ignore"):
    rank = np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))
pool = rank[5_000_000:]; rng = np.random.default_rng(42); pool = pool[rng.permutation(len(pool))]
dbr = np.sort(pool[:300_000]); qr = np.sort(pool[300_000:300_000 + NQ])
for nm, rows in (("tdb", dbr), ("qdb" + SFX, qr)):
    if not os.path.exists(f"{S}/{nm}.meta"):
        np.savetxt(f"{S}/{nm}_ids.txt", rows, fmt="%d")
        subprocess.run([f"{W}/bin_fe/zerop_compact_v1", "expand", D + "/zc/afdb", T + "/tier0_proj.f32", f"{S}/{nm}_ids.txt", f"{S}/{nm}", "--gpu"], env=env, check=True)
t0a = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(-1, 512); z3a = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
vec = lambda r: np.hstack([V.l2(np.asarray(t0a[r], np.float32)), np.sqrt(0.5) * V.l2(z3a[r].astype(np.float32))]).astype(np.float32)
Xd, Xq = vec(dbr), vec(qr)
import cupy as cp
Xg = cp.asarray(Xd, dtype=cp.float16); R = Xg[cp.asarray(rng.choice(len(dbr), 20000, replace=False))]; rt = cp.zeros(len(dbr), cp.float32)
for c0 in range(0, len(dbr), 4096):
    Sm = (Xg[c0:c0 + 4096] @ R.T).astype(cp.float32); rt[c0:c0 + 4096] = cp.sort(cp.partition(Sm, Sm.shape[1] - 6, axis=1)[:, -6:], axis=1)[:, :-1].mean(1)
Qg = cp.asarray(Xq, dtype=cp.float16); pairs = []
for q0 in range(0, len(qr), 256):
    Sm = (Qg[q0:q0 + 256] @ Xg.T).astype(cp.float32) - 0.5 * rt[None, :]
    top = cp.asnumpy(cp.argpartition(-Sm, 600, axis=1)[:, :600])
    for i in range(top.shape[0]):
        rnd = rng.choice(len(dbr), 400, replace=False)
        for j in np.unique(np.concatenate([top[i], rnd])): pairs.append((q0 + i, j))
pairs = np.array(pairs); print("pairs", len(pairs), flush=True)
k2n = {}; want = set(int(keys[r]) for r in np.concatenate([dbr, qr]))
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: k2n[int(k)] = n
qn = [k2n[int(keys[r])] for r in qr]; tn = [k2n[int(keys[r])] for r in dbr]
cands = f"{S}/cands{SFX}.tsv"
with open(cands, "w") as f:
    for a, b in pairs: f.write(f"{qn[a]}\t{tn[b]}\n")
hits = f"{S}/hits{SFX}.tsv"
if not os.path.exists(hits):
    subprocess.run([f"{W}/bin_fe/zerop_fe_gpu_v5", "search", f"{S}/qdb{SFX}", f"{S}/tdb", hits, "--cands-tsv", cands, "--topk", "1000", "--max-out", "1000",
                    "--no-exclude-self", "--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0",
                    "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"], check=True)
qi = {n: i for i, n in enumerate(qn)}; ti = {n: i for i, n in enumerate(tn)}; rows = []
for l in open(hits):
    p = l.rstrip("\n").split("\t"); rows.append((qi[p[0]], ti[p[1]], float(p[4]), float(p[2])))
rows = np.array(rows)
np.savez(out, q_rows=qr, t_rows=dbr, qi=rows[:, 0].astype(np.int32), ti=rows[:, 1].astype(np.int32), tm=rows[:, 2].astype(np.float32), score=rows[:, 3].astype(np.float32))
print("wrote", out, len(rows), "TM>=0.5:", int((rows[:, 2] >= 0.5).sum()), flush=True)
