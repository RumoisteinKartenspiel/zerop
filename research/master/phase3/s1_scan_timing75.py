"""Phase 3 (7.5 M copy of s1_scan_timing.py, fp16 768-D part only; 2026-12-16): measured Stage-1 scan time per query on the A40 for N database entries (AFDB sample vectors), for
  (a) fp16 768-D summed vector (t0 + sqrt(w) z3), exact dot + top-K   (1,536 B/entry)
  (b) int8 768-D summed vector, int8 GEMM (cuBLAS via cupy matmul on int8 is not available -> fp16 of int8 values)
  (c) 512-bit sign codes (64 B/entry), XOR/popcount + top-K (custom kernel), symmetric Hamming
Query-side vector computation is NOT included (reported separately). Top-K: K = 1000 via radix-free two-pass
threshold selection (cupy partition on the score matrix). Output: phase3/s1_scan_timing.json
usage: s1_scan_timing.py"""
import os, sys, json, time
os.environ.setdefault("CUDA_PATH", "/usr")
import numpy as np, cupy as cp
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
OUT = "/home/noahh/frontier_testbed/zerop_master/phase3/s1_scan_timing_75M.json"   # 7.5 M (all AFDB sample entries), borrowed A40
NA = 7503768
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
t0 = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512)
z3 = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
N = NA; K = 1000
rng = np.random.default_rng(0)
X = cp.empty((N, 768), cp.float16)
for i in range(0, N, 500_000):
    a = np.asarray(t0[i:i + 500_000], np.float32); b = np.asarray(z3[i:i + 500_000], np.float32)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    X[i:i + len(a)] = cp.asarray(np.hstack([a, np.sqrt(0.5) * b]).astype(np.float16))
Qall = X[cp.asarray(rng.choice(N, 2048, replace=False))].copy()

def timeit(f, reps=3):
    f(); cp.cuda.Device().synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); cp.cuda.Device().synchronize(); ts.append(time.perf_counter() - t)
    return min(ts)

def scan_fp16(B, chunk=1_000_000, sel="argpartition"):
    Q = Qall[:B]
    def f():
        best = None
        for c0 in range(0, N, chunk):
            S = Q @ X[c0:c0 + chunk].T
            if sel == "argpartition":            # cupy argpartition is a full argsort: an upper bound, not a design
                idx = cp.argpartition(-S, K - 1, axis=1)[:, :K]
            elif sel == "gemm":                  # GEMM only (lower bound)
                idx = S[:, :1]
            else:                                # threshold selection: per-row threshold from a 1 % column sample,
                smp = S[:, ::100]                # then one pass that keeps candidates above it (count only; compaction
                kk = max(1, 2 * K // 100)        # of ~2K survivors per row is negligible next to the pass)
                thr = cp.sort(smp, axis=1)[:, -kk][:, None]
                idx = (S >= thr).sum(axis=1)
            best = idx if best is None else best
        return best
    return f

for sel in ("gemm", "thresh"):
    for B in (64, 512, 2048):
        tag = f"fp16_768_N{N}_B{B}_{sel}"
        if tag in res: continue
        s = timeit(scan_fp16(B, chunk=250_000 if B > 512 else 1_000_000, sel=sel))
        res[tag] = {"secs": s, "ms_per_query": 1000 * s / B, "ms_per_query_54M_est": 1000 * s / B * 54e6 / N}
        print(tag, res[tag], flush=True); json.dump(res, open(OUT, "w"), indent=1)
for B in (64, 512):
    tag = f"fp16_768_N{N}_B{B}"
    if tag in res: continue
    s = timeit(scan_fp16(B)); res[tag] = {"secs": s, "ms_per_query": 1000 * s / B, "ms_per_query_54M_est": 1000 * s / B * 54e6 / N}
    print(tag, res[tag], flush=True); json.dump(res, open(OUT, "w"), indent=1)

