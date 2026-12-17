#!/usr/bin/env python3
"""SP (owner 2026-12-17, "queue both": speed fixes + lossy 7.5 M store). Speed parts of the compact 1 B configuration on
one quiet A40, measured instead of modelled:
  expand   : zerop_compact_v1 vs zerop_compact_v2 (v2 = OpenMP stock-DB writer + parallel feature copy; output checked
             bit-identical here) on the REAL union of a query batch's 32 B code shortlists at 7.5 M
             (dump 2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004@all), K = 3,000 / 10,000, B = 1 / 30 / 300. Process wall time
             (includes CUDA init), per query = wall / B.
  z3_gpu   : z3 rerank vectors from 3Di on the GPU (CuPy: 3-mer counts, smoothing as one 8000 x 8000 matmul = kron(F,F,F),
             projection) vs Z3Model.transform on the CPU; agreement of the int8 codes. S = 3,000 / 30,000.
  warm_pca : rerank from an int8 256-D copy held in host RAM (warm tier, 256 B/entry): gather + int dot, S = 3,000 / 30,000,
             B = 1 / 30.
writes e_review/sp/sp_timing.json (resumable; SP_SMOKE=1 for a tiny run into SP_OUT)."""
import os, sys, json, time, subprocess, fcntl, numpy as np
os.environ.setdefault("CUDA_PATH", "/usr")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"; O = W + "/e_review/sp"; os.makedirs(O, exist_ok=True)
SMOKE = os.environ.get("SP_SMOKE") == "1"
OUT = os.environ.get("SP_OUT", O + "/sp_timing.json"); TMP = "/dev/shm/zerop_master/sp"; os.makedirs(TMP, exist_ok=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
DUMP = W + "/phase1/contam/dump50k.2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004@all.npz"
top = np.load(DUMP)["top"]; NQ = top.shape[0]
rng = np.random.default_rng(20261217)
TH = os.environ.get("OMP_NUM_THREADS", "16")

# ---------------------------------------------------------------- expand v1 vs v2 on real batch unions
def expand(ver, ids, pre):
    f = pre + ".ids.txt"; np.savetxt(f, ids, fmt="%d")
    env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS=TH)
    lk = open("/dev/shm/zerop_master/expand.lock", "a"); fcntl.flock(lk, fcntl.LOCK_EX)
    t = time.perf_counter()
    p = subprocess.run([W + f"/bin_fe/zerop_compact_{ver}", "expand", D + "/zc/afdb", T + "/tier0_proj.f32", f, pre, "--gpu"], env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t; fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
    return dt, p.returncode, (p.stderr.strip().splitlines() or [""])[-1]
def clean(pre):
    for e in ("meta", "aa", "ca", "feat_u8", "rscale_f32", "tier0_fp16", "ids.txt"):
        try: os.remove(pre + "." + e)
        except FileNotFoundError: pass
if "expand" not in res:
    rows = []
    plan = [(3000, 1, 2), (3000, 30, 1)] if SMOKE else [(3000, 1, 5), (3000, 30, 3), (3000, 300, 1), (10000, 1, 5), (10000, 30, 2), (10000, 300, 1)]
    checked = False
    for K, B, nrep in plan:
        if top.shape[1] < K: continue
        for b in range(nrep):
            s = b * B
            if s + B > NQ: break
            blk = top[s:s + B, :K]; u = np.unique(blk[blk >= 0])
            for ver in ("v1", "v2"):
                pre = f"{TMP}/x_{ver}"; dt, rc, log = expand(ver, u, pre)
                rows.append({"K": K, "B": B, "batch": b, "ver": ver, "entries": int(len(u)), "secs": dt, "rc": rc, "ms_per_query": 1000 * dt / B, "log": log})
                print("expand", rows[-1], flush=True)
            if not checked and K == 3000 and B == 30:   # bit-identity v1 vs v2 on one real batch
                expand("v1", u, f"{TMP}/c1"); expand("v2", u, f"{TMP}/c2")
                same = {e: open(f"{TMP}/c1.{e}", "rb").read() == open(f"{TMP}/c2.{e}", "rb").read() for e in ("meta", "aa", "ca", "feat_u8", "rscale_f32", "tier0_fp16")}
                res["expand_identical"] = same; checked = True; print("identical", same, flush=True); clean(f"{TMP}/c1"); clean(f"{TMP}/c2")
            for ver in ("v1", "v2"): clean(f"{TMP}/x_{ver}")
    res["expand"] = rows; save()

# ---------------------------------------------------------------- z3 on the GPU
ssidx = {}
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split(); ssidx[int(k)] = (int(o), int(s_))
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def read3di(rows_):
    out = []
    with open(D + "/fsdb/afdb50_ss", "rb") as fh:
        for r in rows_:
            o, s_ = ssidx[int(keys[r])]; fh.seek(o); out.append(fh.read(s_ - 2).decode())
    return out
if "z3_gpu" not in res:
    import cupy as cp
    zm = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz")
    K3 = cp.asarray(np.kron(np.kron(zm.F, zm.F), zm.F).astype(np.float32)); Vg = cp.asarray(zm.V.astype(np.float32)); mu = cp.asarray(zm.mu.astype(np.float32))
    enc = cp.asarray(V._ENC)
    def z3_gpu(seqs, chunk=4000):
        outs = []
        for i in range(0, len(seqs), chunk):
            ss = seqs[i:i + chunk]; n = len(ss)
            Ls = np.array([len(s) for s in ss], np.int64); off = np.zeros(n + 1, np.int64); off[1:] = np.cumsum(Ls)
            a = enc[cp.asarray(np.frombuffer("".join(ss).encode(), np.uint8))]
            tot = int(off[-1]); ent = cp.asarray(np.repeat(np.arange(n), Ls))
            if tot < 3: outs.append(cp.zeros((n, 256), cp.float32)); continue
            x0, x1, x2 = a[:-2].astype(cp.int64), a[1:-1].astype(cp.int64), a[2:].astype(cp.int64)
            ok = (x0 < 20) & (x1 < 20) & (x2 < 20) & (ent[:-2] == ent[2:])
            code = (cp.minimum(x0, 19) * 20 + cp.minimum(x1, 19)) * 20 + cp.minimum(x2, 19)
            X = cp.bincount(ent[:-2][ok] * 8000 + code[ok], minlength=n * 8000).astype(cp.float32).reshape(n, 8000)
            Xs = X @ K3
            R = cp.sqrt(cp.maximum(Xs, 0)); R /= cp.maximum(cp.linalg.norm(R, axis=1, keepdims=True), 1e-9)
            P = (R - mu) @ Vg; P /= cp.maximum(cp.linalg.norm(P, axis=1, keepdims=True), 1e-9)
            q = cp.clip(cp.rint(P / zm.clip * 127), -127, 127).astype(cp.int8); outs.append(q)
        return cp.concatenate(outs)
    rows = []
    for S in ((1000,) if SMOKE else (3000, 30000)):
        sel = np.sort(rng.choice(len(keys), S, replace=False)); seqs = read3di(sel)
        z3_gpu(seqs[:200]); cp.cuda.Device().synchronize()
        ts = []
        for _ in range(3):
            t = time.perf_counter(); qg = z3_gpu(seqs); cp.cuda.Device().synchronize(); ts.append(time.perf_counter() - t)
        t = time.perf_counter(); qc = zm.transform(seqs, int8=True); tc = time.perf_counter() - t
        qg = cp.asnumpy(qg); eq = float((qg == qc).mean()); mx = int(np.abs(qg.astype(np.int16) - qc.astype(np.int16)).max())
        rows.append({"S": S, "gpu_s": min(ts), "cpu_s": tc, "int8_equal_frac": eq, "int8_max_absdiff": mx}); print("z3_gpu", rows[-1], flush=True)
    res["z3_gpu"] = rows; save()

# ---------------------------------------------------------------- warm int8 PCA-256 copy in host RAM
if "warm_pca" not in res:
    X = np.load(D + "/vec/afdb.z3i8.npy")   # 7.5 M x 256 int8 = shape of an int8 PCA-256 copy; loaded fully into RAM
    rows = []
    for S in (3000, 30000):
        for B in (1, 30):
            q = rng.integers(-127, 128, size=(B, 256)).astype(np.int32)
            ids = [np.sort(rng.choice(X.shape[0], S, replace=False)) for _ in range(B)]
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                for b in range(B): (X[ids[b]].astype(np.int32) @ q[b])
                ts.append(time.perf_counter() - t)
            rows.append({"S": S, "B": B, "secs": min(ts), "ms_per_query": 1000 * min(ts) / B}); print("warm", rows[-1], flush=True)
    res["warm_pca"] = rows; res["warm_pca_note"] = "gather + int32 dot on the CPU, one thread (numpy); host RAM 256 B/entry (1.9 GB at 7.5 M, 256 GB at 1 B)"; save()
print("done", OUT)
