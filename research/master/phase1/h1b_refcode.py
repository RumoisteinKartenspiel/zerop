"""H2 test T4 (owner 2026-12-17, 1 B hypotheses): reference-based (compressive) coordinate storage. Does the cost of
storing a structure fall as the databank grows, because a close relative is already stored?
For 2,000 random entries of the 0.5 M AFDB subset: reference = nearest other entry by t0 cosine inside the nested
subset of size N (0.5 M, 2 M, 7.5 M; splitmix seed 20261215 as all scale runs); Foldseek TM-align (exact) gives the residue
correspondence; Kabsch superposition on the aligned pairs. Cα coded at a target error r (uniform quantiser, step 2r
per coordinate, closed loop) either
  base : DPCM, x_i - x^_{i-1} (what Foldseek / zerop v2 compact coordinates do; no reference)
  ref  : aligned residues as residual to the superposed reference, x_i - (R y_j + t), or as delta-of-reference
         (x_i - x^_{i-1}) - R (y_j - y_{j-1}) (best of the two per entry); unaligned residues DPCM;
         + per-entry overhead: reference id (log2 N bits), rotation + translation (12 B), zstd(cigar)
Bits = order-0 entropy of the quantised symbols over all 2,000 entries (an adaptive arithmetic coder gets within a few %).
Output per N and r: B/res base vs ref, fraction of residues aligned, reference TM, reconstruction RMSD.
usage: h1b_refcode.py OUT.json"""
import sys, os, json, time, subprocess, glob, numpy as np, zstandard
W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
FS = "/home/noahh/programs/foldseek/bin/foldseek"; ADB = D + "/fsdb/afdb50"
out = sys.argv[1]; NM = 2000; t_start = time.time()
keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); NA = len(keys)


def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return x ^ (x >> np.uint64(31))


with np.errstate(over="ignore"): perm = np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))
rank = np.empty(NA, np.int64); rank[perm] = np.arange(NA)          # entry i is in subset N iff rank[i] < N
SIZES = {"0.5M": 500000, "2M": 2000000, "7.5M": NA}
members = np.sort(np.random.default_rng(7).choice(perm[:500000], NM, replace=False))
# nearest neighbour by t0 cosine within each nested subset (GPU if available)
try:
    import cupy as xp; xp.zeros(1)
except Exception:
    xp = np
T0 = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512)
M = np.asarray(T0[members], np.float32); M /= np.linalg.norm(M, axis=1, keepdims=True); Mg = xp.asarray(M.astype(np.float16))
best = {k: [np.full(NM, -9.0, np.float32), np.zeros(NM, np.int64)] for k in SIZES}
tn = time.time()
for c in range(0, NA, 1000000):
    blk = np.asarray(T0[c:c + 1000000], np.float32); blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-9)
    S = Mg @ xp.asarray(blk.astype(np.float16)).T; S = S.astype(xp.float32)
    idx = np.arange(c, c + len(blk)); self_ = xp.asarray(members[:, None] == idx[None, :]); S[self_] = -9
    rk = xp.asarray(rank[idx])
    for k, n in SIZES.items():
        Sk = xp.where(rk[None, :] < n, S, -9.0); a = Sk.argmax(1); v = Sk[xp.arange(NM), a]
        a, v = (a.get(), v.get()) if xp is not np else (a, v)
        upd = v > best[k][0]; best[k][0][upd] = v[upd]; best[k][1][upd] = idx[a[upd]]
nn_s = time.time() - tn
# TM-align member -> reference with Foldseek (exact), keys = Foldseek DB keys
X = f"{SH}/tmp/h1b_ref_{os.getpid()}"; os.makedirs(X, exist_ok=True)
pairs = sorted({(int(keys[m]), int(keys[best[k][1][i]])) for k in SIZES for i, m in enumerate(members)})
with open(f"{X}/pref.tsv", "w") as f:
    for q, t in pairs: f.write(f"{q}\t{t}\t0\t0\n")
TH = os.environ.get("OMP_NUM_THREADS", "16")
for c in ([FS, "tsv2db", f"{X}/pref.tsv", f"{X}/pref", "--output-dbtype", "7", "-v", "1"],
          [FS, "tmalign", ADB, ADB, f"{X}/pref", f"{X}/aln", "--threads", TH, "--tmalign-fast", "0", "-a", "1", "-v", "1"],
          [FS, "convertalis", ADB, ADB, f"{X}/aln", f"{X}/aln.tsv", "--format-mode", "4", "--format-output",
           "query,target,qstart,tstart,cigar,alntmscore,qlen,tlen", "--threads", TH, "-v", "1"]):
    subprocess.run(["nice", "-n", "19"] + c, check=True)
# convertalis prints names; map name -> key
look = {}
for l in open(ADB + ".lookup"):
    k, n, _ = l.split("\t", 2); look.setdefault(n, int(k))
ALN = {}
for l in list(open(f"{X}/aln.tsv"))[1:]:
    q, t, qs, ts, cig, tm, ql, tl = l.rstrip("\n").split("\t")
    ALN[(look[q], look[t])] = (int(qs) - 1, int(ts) - 1, cig, float(tm))
subprocess.run(["rm", "-rf", X])
# Cα decoding (Foldseek _ca: int32 start + int16 deltas in 0.001 A, or float32)
import pandas as pd
ic = pd.read_csv(ADB + "_ca.index", sep="\t", header=None, dtype=np.int64).to_numpy(); kpos = {int(k): i for i, k in enumerate(ic[:, 0])}
CA = np.memmap(ADB + "_ca", np.uint8, "r")


ia = pd.read_csv(ADB + ".index", sep="\t", header=None, dtype=np.int64).to_numpy(); kL = {int(k): int(l) - 2 for k, _, l in ia}


def ca(key):
    _, o, n = ic[kpos[key]]; r = CA[o:o + n - 1]; n = len(r); L = kL[key]
    if n in (6 * L + 6, 6 * L + 7):
        xyz = np.empty((3, L), np.int64)
        for k in range(3):
            o2 = k * (2 * L + 2); xyz[k, 0] = np.frombuffer(r, "<i4", 1, o2)[0]; xyz[k, 1:] = np.frombuffer(r, "<i2", L - 1, o2 + 4)
        return np.cumsum(xyz, 1).T / 1000.0
    return np.frombuffer(r, "<f4", 3 * L).reshape(3, L).T.astype(np.float64)


def cigar_pairs(qs, ts, cig):
    import re
    i, j, P = qs, ts, []
    for n, op in re.findall(r"(\d+)([MID])", cig):
        n = int(n)
        if op == "M": P += [(i + k, j + k) for k in range(n)]; i += n; j += n
        elif op == "I": i += n
        else: j += n
    return P


def kabsch(A, B):   # R, t minimising |R B + t - A|
    ca_, cb = A.mean(0), B.mean(0); H = (B - cb).T @ (A - ca_); U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); Dm = np.diag([1, 1, d]); R = Vt.T @ Dm @ U.T
    return R, ca_ - R @ cb


def ent_bits(sym):
    if len(sym) == 0: return 0.0
    _, c = np.unique(sym, return_counts=True); p = c / c.sum(); return float(-(c * np.log2(p)).sum())


res = {"protocol": __doc__, "members": NM, "nn_seconds": nn_s, "scales": {}}
zc = zstandard.ZstdCompressor(level=19)
for r_err in (0.1, 0.2, 0.5):
    q = 2 * r_err
    for k, n in SIZES.items():
        base_sym, ref_sym, nres, over_bits, aligned, tms, rmsd_b, rmsd_r = [], [], 0, 0.0, 0, [], [], []
        for i, m in enumerate(members):
            mk, rk_ = int(keys[m]), int(keys[best[k][1][i]]); x = ca(mk); L = len(x); nres += L
            # base: closed-loop DPCM
            xh = np.zeros_like(x); sb = []
            for a in range(L):
                pred = xh[a - 1] if a else np.zeros(3); s = np.round((x[a] - pred) / q); sb.append(s); xh[a] = pred + s * q
            sb = np.array(sb, np.int64); base_sym.append(sb); rmsd_b.append(np.sqrt(((xh - x) ** 2).sum(1).mean()))
            al = ALN.get((mk, rk_))
            if al is None or len(cigar_pairs(*al[:3])) < 3:
                ref_sym.append((sb, None)); over_bits += 1; continue
            P = cigar_pairs(*al[:3]); y = ca(rk_); P = [(a, b) for a, b in P if a < L and b < len(y)]
            Rm, tv = kabsch(x[[a for a, _ in P]], y[[b for _, b in P]]); yt = y @ Rm.T + tv; amap = dict(P)
            best_mode = None
            for mode in ("res", "dref"):
                xh = np.zeros_like(x); s_al, s_un = [], []
                for a in range(L):
                    if a in amap and (mode == "res" or (a - 1 in amap and a > 0)):
                        b = amap[a]; pred = yt[b] if mode == "res" else xh[a - 1] + (yt[b] - yt[amap[a - 1]])
                        s = np.round((x[a] - pred) / q); s_al.append(s)
                    else:
                        pred = xh[a - 1] if a else np.zeros(3); s = np.round((x[a] - pred) / q); s_un.append(s)
                    xh[a] = pred + s * q
                rm = np.sqrt(((xh - x) ** 2).sum(1).mean())
                cand = (np.array(s_al, np.int64).reshape(-1, 3), np.array(s_un, np.int64).reshape(-1, 3), mode, rm)
                # pick by a quick proxy (sum of |symbols|), final bits use pooled entropies
                cost = np.abs(cand[0]).sum() + np.abs(cand[1]).sum()
                if best_mode is None or cost < best_mode[0]: best_mode = (cost, cand)
            ref_sym.append((best_mode[1][0], best_mode[1][1])); rmsd_r.append(best_mode[1][3])
            over_bits += np.log2(n) + 96 + 8 * len(zc.compress(al[2].encode())) + 1
            aligned += len(P); tms.append(al[3])
        B_base = ent_bits(np.vstack(base_sym).ravel()) / 8 / nres
        al_all = np.vstack([a for a, u in ref_sym if u is not None] or [np.zeros((0, 3), np.int64)])
        un_all = np.vstack([u if u is not None else a for a, u in ref_sym])
        B_ref = (ent_bits(al_all.ravel()) + ent_bits(un_all.ravel()) + over_bits) / 8 / nres
        rec = {"N": n, "target_err_A": r_err, "B_per_res_base": B_base, "B_per_res_ref": B_ref, "ratio": B_ref / B_base,
               "frac_res_aligned": aligned / nres, "ref_tm_median": float(np.median(tms)) if tms else None,
               "ref_tm_mean": float(np.mean(tms)) if tms else None, "rmsd_base": float(np.mean(rmsd_b)),
               "rmsd_ref": float(np.mean(rmsd_r)) if rmsd_r else None, "nn_cos_mean": float(best[k][0].mean()),
               "overhead_B_per_res": over_bits / 8 / nres}
        res["scales"][f"{k}_r{r_err}"] = rec; print(k, r_err, rec, flush=True)
res["total_s"] = time.time() - t_start
json.dump(res, open(out, "w"), indent=1)
