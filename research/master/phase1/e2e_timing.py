"""End-to-end ms/query of the compact 1 B configurations (owner 2026-12-17: paper table needs ms/query, compared with
zerop v2 and Foldseek-GPU; sub-experiments + extrapolation where a full run does not fit).

Pipeline per query: code scan (32 B / 64 B sign codes) -> top-S shortlist -> exact M2 rerank (recompute t0 from the
decoded + featurized structure, z3 from 3Di) -> top-K into SW -> 3D on top-R.
Features of the S shortlist entries are computed once and reused by SW (K and R are subsets of S), so the per-query
cost is scan + featurize(S) + z3(S) + engine(K, R). Stages measured here on GPU 6 (one A40):
  scan       : XOR/popcount kernel + top-S selection on device-resident random codes (timing does not depend on content),
               N = 11,211 / 0.5 M / 7.5 M, 32 B and 64 B, B = 1 and 30 queries per launch. 1 B is extrapolated linearly in N
               over 2 GPUs (two shards in parallel) and checked against S3.
  featurize  : zerop_compact_v1 expand --gpu (decode + 55D features + t0, written to /dev/shm) for S random AFDB entries,
               S = 100 / 1,000 / 3,000 / 10,000 / 30,000; fixed cost from the S = 100 run. Lossy codec: same featurizer;
               codec decode runs at 265 M res/s (h_codec RESULTS section 8), added from that measurement.
  z3         : Z3Model.transform of S 3Di strings (CPU) + 3Di read.
  cold PCA   : alternative rerank, S random 256 B reads from a 7.5 M x 256 B file after posix_fadvise(DONTNEED).
  sharing    : unique shortlist entries per query for batches of 1 / 30 / 300 queries from the real 7.5 M code dumps
               (featurize cost per query in batch mode = unique entries / B).
  3Di bytes  : 3Di is needed to recompute z3 but is not in the compact store: zstd -19 size of 3Di (B/res), reported so
               the paper table can add it to disk B/res.
Engine (SW + 3D) times are measured elsewhere on the same GPU and reused: SCOPe K = 1000 (e_review/x1 timing JSON),
7.5 M middle stage (phase 8 / S4). Writes e_review/e2e/e2e_timing.json.
usage: e2e_timing.py   (queue job, CUDA_VISIBLE_DEVICES=6)"""
import os, sys, json, time, glob, subprocess, fcntl, numpy as np
os.environ.setdefault("CUDA_PATH", "/usr")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"; O = W + "/e_review/e2e"; os.makedirs(O, exist_ok=True)
SMOKE = os.environ.get("E2E_SMOKE") == "1"
OUT = os.environ.get("E2E_OUT", O + "/e2e_timing.json"); TMP = "/dev/shm/zerop_master/e2e"; os.makedirs(TMP, exist_ok=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
NE = 7503768; rng = np.random.default_rng(20261217)

# ---------------------------------------------------------------- scan
if "scan" not in res:
    import cupy as cp
    ker = {}
    for W8 in (4, 8):
        ker[W8] = cp.RawKernel(r'''
extern "C" __global__ void ham(const unsigned long long* __restrict__ q, const unsigned long long* __restrict__ x,
                               int N, int B, unsigned short* __restrict__ out){
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= N) return;
  unsigned long long xv[%d]; for (int w = 0; w < %d; w++) xv[w] = x[(size_t)t * %d + w];
  for (int b = 0; b < B; b++){ int d = 0; for (int w = 0; w < %d; w++) d += __popcll(xv[w] ^ q[b * %d + w]); out[(size_t)b * N + t] = (unsigned short)d; }
}''' % (W8, W8, W8, W8, W8), "ham")
    def topS(Sm, S):   # threshold selection: sample -> threshold -> compact -> exact top-S among the survivors
        smp = Sm[:, ::64].astype(cp.float32); kk = max(1, int(2 * S / 64)); thr = cp.sort(smp, axis=1)[:, min(kk, smp.shape[1] - 1)][:, None]
        out = []
        for b in range(Sm.shape[0]):
            idx = cp.nonzero(Sm[b] <= thr[b])[0]
            if idx.size > S: idx = idx[cp.argpartition(Sm[b, idx], S)[:S]]
            out.append(idx)
        return out
    rows = []
    for N in ((11211,) if SMOKE else (11211, 500000, NE)):
        for nb in (256, 512):
            W8 = nb // 64; x = cp.random.randint(0, 2**63 - 1, size=(N, W8), dtype=cp.int64).view(cp.uint64)
            for B in (1, 30):
                q = cp.random.randint(0, 2**63 - 1, size=(B, W8), dtype=cp.int64).view(cp.uint64); o = cp.empty((B, N), cp.uint16)
                S = min(3000 if N < 1e6 else 30000, N - 1)
                def f():
                    ker[W8](((N + 255) // 256,), (256,), (q, x, np.int32(N), np.int32(B), o)); topS(o, S)
                f(); cp.cuda.Device().synchronize(); ts = []
                for _ in range(5):
                    t = time.perf_counter(); f(); cp.cuda.Device().synchronize(); ts.append(time.perf_counter() - t)
                rows.append({"N": N, "bits": nb, "B": B, "S": S, "secs_min": min(ts), "ms_per_query": 1000 * min(ts) / B})
                print("scan", rows[-1], flush=True)
            del x
    res["scan"] = rows; res["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode(); save()

# ---------------------------------------------------------------- featurize (decode + 55D + t0) from the compact store
if "featurize" not in res:
    env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="16")
    rows = []
    for S in ((100, 1000) if SMOKE else (100, 1000, 3000, 10000, 30000)):
        for r in range(3):
            ids = np.sort(rng.choice(NE, S, replace=False)); f = f"{TMP}/ids_{S}.txt"; np.savetxt(f, ids, fmt="%d")
            pre = f"{TMP}/x_{S}"
            lk = open("/dev/shm/zerop_master/expand.lock", "a"); fcntl.flock(lk, fcntl.LOCK_EX)   # no concurrent expansion
            t = time.perf_counter()
            p = subprocess.run([W + "/bin_fe/zerop_compact_v1", "expand", D + "/zc/afdb", T + "/tier0_proj.f32", f, pre, "--gpu"],
                               env=env, capture_output=True, text=True)
            dt = time.perf_counter() - t; fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
            nres = os.path.getsize(pre + ".aa") if os.path.exists(pre + ".aa") else None
            rows.append({"S": S, "rep": r, "secs": dt, "rc": p.returncode, "residues": nres, "err": p.stderr[-300:] if p.returncode else ""})
            print("feat", rows[-1], flush=True)
            for g in glob.glob(pre + ".*"): os.remove(g)
    res["featurize"] = rows; save()

# ---------------------------------------------------------------- z3 recompute from 3Di
lookup = {}; ssidx = {}
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split(); ssidx[int(k)] = (int(o), int(s_))
if "z3" not in res:
    zm = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz"); keys = list(ssidx.keys())
    rows = []
    with open(D + "/fsdb/afdb50_ss", "rb") as fh:
        for S in ((1000,) if SMOKE else (1000, 3000, 10000, 30000)):
            sel = [keys[i] for i in rng.choice(len(keys), S, replace=False)]
            t = time.perf_counter(); seqs = []
            for k in sel:
                o, s_ = ssidx[k]; fh.seek(o); seqs.append(fh.read(s_ - 2).decode())
            t1 = time.perf_counter(); zm.transform(seqs); t2 = time.perf_counter()
            rows.append({"S": S, "read_s": t1 - t, "transform_s": t2 - t1}); print("z3", rows[-1], flush=True)
    res["z3"] = rows; save()

# ---------------------------------------------------------------- cold PCA-256 reads
if "cold_pca" not in res:
    f = D + "/vec/afdb.z3i8.npy"; rows = []   # 7.5 M x 256 int8: same shape as an int8 PCA-256 copy
    hdr = 128
    for S in (3000, 30000):
        fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        ids = np.sort(rng.choice(NE, S, replace=False)); t = time.perf_counter()
        for i in ids: os.pread(fd, 256, hdr + int(i) * 256)
        dt = time.perf_counter() - t; os.close(fd); rows.append({"S": S, "secs": dt}); print("cold", rows[-1], flush=True)
    res["cold_pca"] = rows; save()

# ---------------------------------------------------------------- candidate sharing across a query batch (real dumps)
if "sharing" not in res:
    rows = []
    for tag in ("2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004@all", "sum0.5+csls@all"):
        p = W + f"/phase1/contam/dump50k.{tag}.npz"
        if not os.path.exists(p): continue
        top = np.load(p)["top"]
        for K in (1000, 3000, 10000):
            if top.shape[1] < K: continue
            for B in (1, 30, 300):
                u = []
                for s in range(0, 300 - B + 1, B):
                    blk = top[s:s + B, :K]; u.append(len(np.unique(blk[blk >= 0])) / B)
                rows.append({"dump": tag, "K": K, "B": B, "unique_per_query": float(np.mean(u))})
    res["sharing"] = rows; save(); print("sharing", rows, flush=True)

# ---------------------------------------------------------------- 3Di storage cost
if "tdi_bytes" not in res:
    n = 2_000_000 if SMOKE else 200_000_000; f = D + "/fsdb/afdb50_ss"
    with open(f, "rb") as fh: buf = fh.read(n)
    raw = bytes(c for c in buf if c not in (10, 0)) if False else buf.replace(b"\n", b"").replace(b"\0", b"")
    p = subprocess.run(["zstd", "-19", "--long=27", "-T16", "-c"], input=raw, capture_output=True)
    res["tdi_bytes"] = {"residues": len(raw), "zstd19_bytes": len(p.stdout), "B_per_res": len(p.stdout) / len(raw)}
    save(); print("tdi", res["tdi_bytes"], flush=True)
print("done", OUT)
