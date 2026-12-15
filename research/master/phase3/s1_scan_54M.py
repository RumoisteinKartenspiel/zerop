"""Phase 3 (coordinator): Stage-1 scan time per query MEASURED at 54 M entries (AFDB50 size) on one A40, using the 5 M
AFDB sample vectors replicated 11x (timing does not depend on vector content). Variants:
  bits512   : 64 B sign codes on the device (3.5 GB), XOR/popcount kernel + threshold selection, chunks of 9 M entries
  pca128    : 128-D vectors (fp16 on the device, 13.8 GB; stands for the 128 B int8 PCA code), GEMM + threshold selection
  fp16_768_stream : full 768-D fp16 vectors (83 GB) do not fit one A40: kept in host RAM and streamed in 2 M-entry chunks
              (pinned double buffer, copy overlapped with GEMM + threshold selection)
Query batches B = 512 / 2048. Output phase3/s1_scan_54M.json. usage: s1_scan_54M.py (GPU 6 queue job)"""
import os, json, time
os.environ.setdefault("CUDA_PATH", "/usr")
import numpy as np, cupy as cp
D = "/home/noahh/frontier_testbed/data/afdb50_sample"; OUT = "/home/noahh/frontier_testbed/zerop_master/phase3/s1_scan_54M.json"
NA = 7503768; N0 = 5_000_000; REP = 11; N = N0 * REP; K = 1000   # 55 M entries
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))
t0 = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512); z3 = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
H = np.empty((N0, 768), np.float16)   # host copy of the 5 M summed vectors
for i in range(0, N0, 500_000):
    a = np.asarray(t0[i:i + 500_000], np.float32); b = np.asarray(z3[i:i + 500_000], np.float32)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9); H[i:i + len(a)] = np.hstack([a, np.sqrt(0.5) * b]).astype(np.float16)
rng = np.random.default_rng(0); Qh = H[rng.choice(N0, 2048, replace=False)]
def timeit(f, reps=3):
    f(); cp.cuda.Device().synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); cp.cuda.Device().synchronize(); ts.append(time.perf_counter() - t)
    return ts
def rec(tag, ts, B, extra=None):
    res[tag] = {"secs_min": min(ts), "secs_all": ts, "ms_per_query": 1000 * min(ts) / B, "N": N, "B": B, **(extra or {})}
    print(tag, res[tag], flush=True); save()
def thresh_count(S, smallest=False):
    smp = S[:, ::100].astype(cp.float32); kk = max(1, 2 * K // 100)
    if smallest: thr = cp.sort(smp, axis=1)[:, kk][:, None]; return (S <= thr).sum(axis=1)
    thr = cp.sort(smp, axis=1)[:, -kk][:, None]; return (S >= thr).sum(axis=1)
# ---- bits512 on the device
ker = cp.RawKernel(r'''
extern "C" __global__ void ham(const unsigned long long* __restrict__ q, const unsigned long long* __restrict__ x,
                               int N, int B, unsigned short* __restrict__ out){
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= N) return;
  unsigned long long xv[8]; for (int w = 0; w < 8; w++) xv[w] = x[(size_t)t * 8 + w];
  for (int b = 0; b < B; b++){ int d = 0; for (int w = 0; w < 8; w++) d += __popcll(xv[w] ^ q[b * 8 + w]); out[(size_t)b * N + t] = (unsigned short)d; }
}''', "ham")
P = cp.asarray(rng.standard_normal((768, 512)).astype(np.float16))
c0 = cp.empty((N0, 8), cp.uint64)
for i in range(0, N0, 500_000):
    c0[i:i + 500_000] = cp.packbits((cp.asarray(H[i:i + 500_000]) @ P > 0).ravel()).reshape(-1, 64).view(cp.uint64).reshape(-1, 8)
codes = cp.tile(c0, (REP, 1)); del c0
qc = cp.packbits((cp.asarray(Qh) @ P > 0).ravel()).reshape(-1, 64).view(cp.uint64).reshape(-1, 8)
for B in (512, 2048):
    tag = f"bits512_N{N}_B{B}"
    if tag in res: continue
    CH = 9_000_000 if B == 512 else 2_000_000
    out = cp.empty((B, CH), cp.uint16)
    def f():
        for s in range(0, N, CH):
            n = min(CH, N - s); o = out[:, :n]
            ker(((n + 255) // 256,), (256,), (qc[:B].ravel(), codes[s:s + n].ravel(), cp.int32(n), cp.int32(B), o))
            thresh_count(o, smallest=True)
    rec(tag, timeit(f), B, {"device_bytes_db": int(codes.nbytes)})
    del out; cp.get_default_memory_pool().free_all_blocks()
del codes; cp.get_default_memory_pool().free_all_blocks()
# ---- 128-D vectors on the device (PCA stand-in: first 128 dims of a random rotation; timing only)
R = cp.asarray(np.linalg.qr(rng.standard_normal((768, 128)))[0].astype(np.float16))
x0 = cp.empty((N0, 128), cp.float16)
for i in range(0, N0, 500_000): x0[i:i + 500_000] = cp.asarray(H[i:i + 500_000]) @ R
X128 = cp.tile(x0, (REP, 1)); del x0; Q128 = cp.asarray(Qh) @ R
for B in (512, 2048):
    tag = f"pca128_fp16_N{N}_B{B}"
    if tag in res: continue
    CH2 = 2_000_000 if B == 2048 else 4_000_000
    def f():
        for s in range(0, N, CH2): thresh_count(Q128[:B] @ X128[s:s + CH2].T)
    rec(tag, timeit(f), B, {"device_bytes_db": int(X128.nbytes)})
del X128; cp.get_default_memory_pool().free_all_blocks()
# ---- full 768-D fp16 streamed from host RAM (pinned double buffer; the 5 M host array is streamed 11 times)
CH3 = 2_000_000; nb = CH3 * 768 * 2
pin = [cp.cuda.alloc_pinned_memory(nb) for _ in range(2)]
pv = [np.frombuffer(p, np.float16, CH3 * 768).reshape(CH3, 768) for p in pin]
dev = [cp.empty((CH3, 768), cp.float16) for _ in range(2)]; st = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
Qd = cp.asarray(Qh)
for B in (512, 2048):
    tag = f"fp16_768_stream_N{N}_B{B}"
    if tag in res: continue
    def f():
        k = 0
        for r in range(REP):
            for s in range(0, N0, CH3):
                j = k % 2; n = min(CH3, N0 - s)
                st[j].synchronize(); pv[j][:n] = H[s:s + n]          # host copy into pinned buffer (CPU)
                with st[j]:
                    dev[j][:n].set(pv[j][:n], stream=st[j]); thresh_count(Qd[:B] @ dev[j][:n].T)
                k += 1
        for s_ in st: s_.synchronize()
    rec(tag, timeit(f, reps=2), B, {"host_bytes_db": int(N) * 1536})
print("done")
