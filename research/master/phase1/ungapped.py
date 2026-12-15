"""Phase 1 direction (1), cheap middle score: ungapped best-diagonal score (max-scoring segment over all diagonals,
Kadane per diagonal) on 3Di (Foldseek 3Di matrix, bit/2) + 0.5 x BLOSUM62 on amino acids, one warp per pair (CUDA via
cupy). Applied to the vector top-K1 of the phase-1 dumps (300 TEST queries, SCOPe40 + 0.5 M AFDB); reports recall of
SCOPe positives in the top 100/300/1000 after reranking by this score, and throughput in cell updates per second.
Writes the reranked top 1000 per query (for rescoring by middle.py-style runs).
usage: ungapped.py DUMP_TAG K1 OUT_PREFIX"""
import sys, os, json, time, numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
tag, K1, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
AA = "ARNDCQEGHILKMFPSTWYV"
B62 = """4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
b62 = np.array([[int(x) for x in l.split()] for l in B62.splitlines()])
m3 = [l.split() for l in open(W + "/phase1/ext/mat3di.out") if not l.startswith("#")]
alph3 = m3[0]; M3 = np.array([[int(x) for x in r[1:]] for r in m3[1:]])
# combined 21x21 x 21x21 lookup avoided: score = M3[a3,b3] + 0.5*B62[a,b]; integers x2 to stay integral
S3 = np.zeros((21, 21), np.int32); S3[:M3.shape[0], :M3.shape[1]] = 2 * M3
SA = np.zeros((21, 21), np.int32); SA[:20, :20] = b62
enc3 = {c: i for i, c in enumerate(alph3)}; encA = {c: i for i, c in enumerate(AA)}
def codes(s3, sa): return np.array([enc3.get(c, 20) for c in s3], np.uint8), np.array([encA.get(c, 20) for c in sa], np.uint8)
kern = cp.RawKernel(r'''
extern "C" __global__ void ungapped(const unsigned char* c3, const unsigned char* ca, const long long* off, const int* len,
    const int* pq, const int* pt, int npairs, const int* S3, const int* SA, int* out) {
  __shared__ int s3[441]; __shared__ int sa[441];
  for (int i = threadIdx.x; i < 441; i += blockDim.x) { s3[i] = S3[i]; sa[i] = SA[i]; }
  __syncthreads();
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= npairs) return;
  int q = pq[warp], t = pt[warp]; int Lq = len[q], Lt = len[t]; long long oq = off[q], ot = off[t];
  int best = 0;
  for (int d = lane - (Lq - 1); d < Lt; d += 32) {     // diagonal: j - i = d
    int i = d < 0 ? -d : 0, j = d < 0 ? 0 : d, run = 0;
    for (; i < Lq && j < Lt; ++i, ++j) {
      int a = c3[oq + i] * 21 + c3[ot + j], b = ca[oq + i] * 21 + ca[ot + j];
      run += s3[a] + sa[b]; if (run < 0) run = 0; if (run > best) best = run;
    }
  }
  for (int o = 16; o; o >>= 1) best = max(best, __shfl_down_sync(0xffffffff, best, o));
  if (lane == 0) out[warp] = best;
}''', "ungapped")
z = np.load(W + f"/phase1/contam/dump50k.{tag}.npz"); qsel, top = z["qsel"], z["top"][:, :K1]
names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
s3s = V.scope_3di(names)
fs = V.read_fsdb("/dev/shm/zerop_master/fs_scope/db"); look = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")}
saa = [fs[look[n]] for n in names]
ar = np.unique(top[top >= 0]); idx3, idxa = {}, {}
for l in open(D + "/fsdb/afdb50_ss.index"): k, o, s_ = l.split(); idx3[int(k)] = (int(o), int(s_))
for l in open(D + "/fsdb/afdb50.index"): k, o, s_ = l.split(); idxa[int(k)] = (int(o), int(s_))
m3m = np.memmap(D + "/fsdb/afdb50_ss", np.uint8, "r"); mam = np.memmap(D + "/fsdb/afdb50", np.uint8, "r")
get = lambda mm, ix, k: bytes(mm[ix[k][0]: ix[k][0] + ix[k][1] - 2]).decode()
ents = [(s3s[i], saa[i]) for i in range(len(names))] + [(get(m3m, idx3, int(keys[r])), get(mam, idxa, int(keys[r]))) for r in ar]
row_of_afdb = {int(r): len(names) + i for i, r in enumerate(ar)}
c3l, cal, lens = [], [], []
for s3_, sa_ in ents:
    L = min(len(s3_), len(sa_)); a, b = codes(s3_[:L], sa_[:L]); c3l.append(a); cal.append(b); lens.append(L)
off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
g = lambda x: cp.asarray(x)
C3, CA, OFF, LEN = g(np.concatenate(c3l)), g(np.concatenate(cal)), g(off), g(np.array(lens, np.int32))
S3g, SAg = g(S3.ravel()), g(SA.ravel())
ent_of = np.where(top < 0, -1 - top, 0); ent_of[top >= 0] = np.vectorize(row_of_afdb.get)(top[top >= 0])
cells = 0; tk = 0.0; scores = np.zeros(top.shape, np.int32)
for qi, q in enumerate(qsel):
    pt = ent_of[qi].astype(np.int32); pq = np.full(len(pt), q, np.int32); o = cp.zeros(len(pt), cp.int32)
    cp.cuda.Device().synchronize(); t = time.time()
    kern(((len(pt) * 32 + 255) // 256,), (256,), (C3, CA, OFF, LEN, g(pq), g(pt), np.int32(len(pt)), S3g, SAg, o))
    cp.cuda.Device().synchronize(); tk += time.time() - t
    scores[qi] = cp.asnumpy(o); cells += int(lens[q]) * int(np.sum(np.array(lens)[pt]))
lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
fam = np.array([lab[n] for n in names]); sf = np.array([".".join(x.split(".")[:3]) for x in fam]); fold = np.array([".".join(x.split(".")[:2]) for x in fam])
uni = set(open(W + "/phase0/split/scope11202_all.txt").read().split()); inu = np.array([n in uni for n in names])
B = [100, 300, 1000]; res = {"vector": {}, "ungapped": {}}
for mode in res:
    rec = {k: [] for k in ("family", "superfamily", "fold")}
    for qi, q in enumerate(qsel):
        o = np.arange(K1) if mode == "vector" else np.argsort(-scores[qi], kind="stable")
        T = top[qi, o]
        for k in rec:
            if k == "family": pos = fam == fam[q]
            elif k == "superfamily": pos = (sf == sf[q]) & (fam != fam[q])
            else: pos = (fold == fold[q]) & (sf != sf[q])
            pos &= inu; pos[q] = False; n = pos.sum()
            if not n: continue
            isp = np.array([(t < 0) and pos[-1 - t] and (-1 - t) != q for t in T[:1000]]); cs = np.cumsum(isp)
            rec[k].append([cs[b - 1] / n for b in B])
    res[mode] = {k: np.mean(v, 0).tolist() for k, v in rec.items()}
    print(mode, {k: [round(x, 3) for x in v] for k, v in res[mode].items()}, flush=True)
o = np.argsort(-scores, axis=1, kind="stable")[:, :1000]
np.savez(outp + "_top1000.npz", qsel=qsel, top=np.take_along_axis(top, o, 1))
json.dump({"tag": tag, "K1": K1, "recall": res, "cells": cells, "kernel_s": tk, "cells_per_s": cells / tk,
           "ms_per_query": 1000 * tk / len(qsel)}, open(outp + ".json", "w"), indent=1)
print("cells/s", cells / tk, "ms/query", 1000 * tk / len(qsel))
