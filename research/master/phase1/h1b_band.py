"""H6 test T2 (owner 2026-12-17, 1 B hypotheses): alignment-free 'band' score at tensor-core speed instead of DP
Smith-Waterman. Per (query, target) pair: residue similarity matrix S = 55 cos(f_i, f_j) - 20 + 1.4 B62(a_i, a_j)
(0p's cell score; cos from one fp16 tensor-core matmul over the 55-D features), then on every diagonal the best
ungapped local segment (Kadane, one GPU thread per diagonal). Scores: 'diag' = best diagonal; 'band3' = sum of the
three best diagonals at least 3 apart (cheap gap proxy). No DP, no traceback, no learned parameters.

usage: h1b_band.py CANDS_TSV K_IN K_OUT OUT_PREFIX [QUERIES=test]
  reads the first K_IN candidates per query from CANDS_TSV (query<TAB>target, best first), scores them, writes
  OUT_PREFIX.{diag,band3}.tsv (query target score, top K_OUT by that score), OUT_PREFIX.band3_cands.tsv (query<TAB>target,
  top K_OUT, for the engine's --cands-tsv) and OUT_PREFIX.json (pairs, cells, seconds, pairs/s, cells/s)."""
import sys, os, json, time, numpy as np, cupy as cp
sys.path.insert(0, "/home/noahh/frontier_testbed/harness"); sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin")
import frontier as F

B62_ORDER = "ARNDCQEGHILKMFPSTWYV"
KERN = cp.RawKernel(r'''
extern "C" __global__ void diag_kadane(const __half* C, const int* aq, const int* at, const float* b62,
    const int* lens, int B, int Lq, int Ltm, int D, float* out) {
  long t = (long)blockIdx.x * blockDim.x + threadIdx.x; if (t >= (long)B * D) return;
  int b = t / D, d = t % D, off = d - (Lq - 1), Lt = lens[b];
  int i0 = off < 0 ? -off : 0; float cur = 0.f, best = 0.f;
  const __half* Cb = C + (long)b * Lq * Ltm; const int* atb = at + (long)b * Ltm;
  for (int i = i0; i < Lq; i++) { int j = i + off; if (j >= Lt) break;
    float s = 55.f * __half2float(Cb[(long)i * Ltm + j]) - 20.f + 1.4f * b62[aq[i] * 21 + atb[j]];
    cur = fmaxf(0.f, cur + s); best = fmaxf(best, cur); }
  out[t] = best; }
''', "diag_kadane", options=("-include", "cuda_fp16.h"))


def main():
    cands, KIN, KOUT, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    qset = sys.argv[5] if len(sys.argv) > 5 else "test"
    S = F.load(); ix = {n: i for i, n in enumerate(S.names)}
    feat = np.array(S.feat, np.float32); feat /= np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-9)
    Fg = cp.asarray(feat.astype(np.float16)); off = S.off; L = S.L
    amap = np.full(256, 20, np.int32)
    for k, c in enumerate(B62_ORDER): amap[ord(c)] = k
    AA = cp.asarray(amap[np.frombuffer("".join(S.seq).encode(), np.uint8)])
    import re
    raw = open("/home/noahh/zerop_v2/cpp/blosum62.inc").read()
    M = np.array([[float(x) for x in r.split(",")] for r in re.findall(r"\{([^{}]*)\}", raw)], np.float32)
    b62 = np.zeros((21, 21), np.float32); b62[:20, :20] = M; b62g = cp.asarray(b62.ravel())
    qs = set(open(f"/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_{qset}.txt").read().split()) if qset != "all" else None
    C = {}
    for l in open(cands):
        q, t = l.rstrip("\n").split("\t")
        if qs is not None and q not in qs: continue
        lst = C.setdefault(q, [])
        if len(lst) < KIN: lst.append(t)
    fo = {k: open(f"{out}.{k}.tsv.tmp", "w") for k in ("diag", "band3")}; fc = open(out + ".band3_cands.tsv.tmp", "w")
    pairs = cells = 0; cp.cuda.Device().synchronize(); t0 = time.time(); CH = 512
    for q, ts in C.items():
        qi = ix[q]; Lq = int(L[qi]); Fq = Fg[off[qi]:off[qi] + Lq]; aq = AA[off[qi]:off[qi] + Lq]
        ti = np.array([ix[t] for t in ts]); order = np.argsort(L[ti]); ti = ti[order]
        sd, sb = np.zeros(len(ti), np.float32), np.zeros(len(ti), np.float32)
        for c0 in range(0, len(ti), CH):
            tb = ti[c0:c0 + CH]; lens = L[tb]; Ltm = int(lens.max()); Bn = len(tb)
            jj = np.minimum(np.arange(Ltm)[None, :], lens[:, None] - 1) + off[tb][:, None]
            jg = cp.asarray(jj); T = Fg[jg]                        # [B, Ltm, 55]
            Cm = cp.matmul(Fq[None], T.transpose(0, 2, 1))           # [B, Lq, Ltm] fp16 (tensor cores)
            at = AA[jg].astype(cp.int32); D = Lq + Ltm - 1
            o = cp.empty(Bn * D, cp.float32); nt = Bn * D
            KERN(((nt + 255) // 256,), (256,), (Cm, aq, at, b62g, cp.asarray(lens.astype(np.int32)), np.int32(Bn), np.int32(Lq), np.int32(Ltm), np.int32(D), o))
            o = o.reshape(Bn, D); d1 = o.max(1)
            o2 = o.copy(); band = cp.zeros(Bn, cp.float32); ar = cp.arange(D)[None, :]
            for _ in range(3):
                a = o2.argmax(1); band += o2[cp.arange(Bn), a]
                o2 = cp.where(cp.abs(ar - a[:, None]) < 3, -1.0, o2)
            sd[c0:c0 + Bn] = cp.asnumpy(d1); sb[c0:c0 + Bn] = cp.asnumpy(band)
            pairs += Bn; cells += int(Lq * lens.sum())
        names = [S.names[j] for j in ti]
        for k, s in (("diag", sd), ("band3", sb)):
            top = np.argsort(-s)[:KOUT]; fo[k].write("".join(f"{q}\t{names[j]}\t{s[j]:.2f}\n" for j in top))
            if k == "band3": fc.write("".join(f"{q}\t{names[j]}\n" for j in top))
    cp.cuda.Device().synchronize(); sec = time.time() - t0
    for k, f in fo.items(): f.close(); os.replace(f"{out}.{k}.tsv.tmp", f"{out}.{k}.tsv")
    fc.close(); os.replace(out + ".band3_cands.tsv.tmp", out + ".band3_cands.tsv")
    rec = {"cands": cands, "k_in": KIN, "k_out": KOUT, "queries": len(C), "pairs": pairs, "cells": cells, "seconds": sec,
           "pairs_per_s": pairs / sec, "gcells_per_s": cells / sec / 1e9, "ms_per_query": 1000 * sec / max(1, len(C)),
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "note": "python loop per query, fp16 matmul + Kadane kernel; no DP"}
    json.dump(rec, open(out + ".json", "w"), indent=1); print(rec)


if __name__ == "__main__":
    main()
