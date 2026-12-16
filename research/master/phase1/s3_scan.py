"""S3 (owner 2026-12-16, billion-scale): synthetic Stage-1 scan with 64-byte sign codes (512 bits), XOR/popcount kernel +
threshold top-K selection, as phase3/s1_scan_54M.py. Content does not change the time, so codes are random bits generated
on the device. Measures ms/query at B = 512 / 2048 for device-resident shards of 55 M / 220 M / 500 M entries, and a
host-streaming fallback (codes in pinned host RAM, copied in chunks with double buffering) for 1 B entries on one GPU.
A 1 B search on GPUs 6 + 7 = two 500 M shards in parallel (time = the slower shard; merge of two top-K lists is negligible).
usage: s3_scan.py OUT_JSON LABEL   (queue job; the runner sets CUDA_VISIBLE_DEVICES)"""
import os, sys, json, time
os.environ.setdefault("CUDA_PATH", "/usr")
import numpy as np, cupy as cp
OUT, LABEL = sys.argv[1], sys.argv[2]; K = 1000
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))
ker = cp.RawKernel(r'''
extern "C" __global__ void ham(const unsigned long long* __restrict__ q, const unsigned long long* __restrict__ x,
                               int N, int B, unsigned short* __restrict__ out){
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= N) return;
  unsigned long long xv[8]; for (int w = 0; w < 8; w++) xv[w] = x[(size_t)t * 8 + w];
  for (int b = 0; b < B; b++){ int d = 0; for (int w = 0; w < 8; w++) d += __popcll(xv[w] ^ q[b * 8 + w]); out[(size_t)b * N + t] = (unsigned short)d; }
}''', "ham")
def thresh_count(S):
    smp = S[:, ::100].astype(cp.float32); kk = max(1, 2 * K // 100); thr = cp.sort(smp, axis=1)[:, kk][:, None]; return (S <= thr).sum(axis=1)
def timeit(f, reps=3):
    f(); cp.cuda.Device().synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); cp.cuda.Device().synchronize(); ts.append(time.perf_counter() - t)
    return ts
gpu = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
qc = cp.random.randint(0, 2**63 - 1, size=(2048, 8), dtype=cp.int64).view(cp.uint64)
def rec(tag, ts, B, extra):
    res[tag] = {"label": LABEL, "gpu": gpu, "secs_min": min(ts), "secs_all": ts, "ms_per_query": 1000 * min(ts) / B, "B": B,
                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg()[0], **extra}
    print(tag, res[tag], flush=True); save()
CH = {512: 9_000_000, 2048: 2_000_000}
for N in (55_000_000, 220_000_000, 500_000_000):
    if all(f"{LABEL}_dev_N{N}_B{B}" in res for B in (512, 2048)): continue
    free, tot = cp.cuda.runtime.memGetInfo()
    if N * 64 + 10_000_000_000 > free * 0.95: print("skip", N, "needs more device memory than free", free, flush=True); continue
    codes = cp.empty((N, 8), cp.uint64)
    for s in range(0, N, 50_000_000): codes[s:s + 50_000_000] = cp.random.randint(0, 2**63 - 1, size=(min(50_000_000, N - s), 8), dtype=cp.int64).view(cp.uint64)
    for B in (512, 2048):
        tag = f"{LABEL}_dev_N{N}_B{B}"
        if tag in res: continue
        out = cp.empty((B, CH[B]), cp.uint16)
        def f():
            for s in range(0, N, CH[B]):
                n = min(CH[B], N - s); o = out[:, :n]
                ker(((n + 255) // 256,), (256,), (qc[:B].ravel(), codes[s:s + n].ravel(), cp.int32(n), cp.int32(B), o)); thresh_count(o)
        rec(tag, timeit(f), B, {"N": N, "mode": "device", "device_bytes_db": int(codes.nbytes), "peak_device_bytes": int(cp.get_default_memory_pool().total_bytes())})
        del out; cp.get_default_memory_pool().free_all_blocks()
    del codes; cp.get_default_memory_pool().free_all_blocks()
# host streaming: 1 B entries = 64 GB; a 2 M-entry pinned chunk pair is re-sent N / chunk times (PCIe-bound, content irrelevant)
NS = 1_000_000_000; C3 = 4_000_000
pin = [cp.cuda.alloc_pinned_memory(C3 * 64) for _ in range(2)]; dev = [cp.empty((C3, 8), cp.uint64) for _ in range(2)]
pv = [np.frombuffer(p, np.uint64, C3 * 8).reshape(C3, 8) for p in pin]
for p in pv: p[:] = np.random.default_rng(0).integers(0, 2**63 - 1, size=p.shape, dtype=np.int64).view(np.uint64)
st = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
for B in (2048, 512):
    tag = f"{LABEL}_stream_N{NS}_B{B}"
    if tag in res: continue
    outs = [cp.empty((B, C3), cp.uint16) for _ in range(2)]
    def f():
        for i, s in enumerate(range(0, NS, C3)):
            j = i % 2; st[j].synchronize()
            with st[j]:
                dev[j].set(pv[j], stream=st[j])
                ker(((C3 + 255) // 256,), (256,), (qc[:B].ravel(), dev[j].ravel(), cp.int32(C3), cp.int32(B), outs[j])); thresh_count(outs[j])
        for s_ in st: s_.synchronize()
    rec(tag, timeit(f, reps=2), B, {"N": NS, "mode": "host_stream_pinned", "host_bytes_db": NS * 64})
    del outs; cp.get_default_memory_pool().free_all_blocks()
print("done", flush=True)
