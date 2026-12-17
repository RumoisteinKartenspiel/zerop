"""X1 (byte budget for a 1 B-entry databank): Stage-1 candidate lists for all 11,211 SCOPe40 domains when the database
keeps only compact sign codes (NB bits = NB/8 bytes per entry, ITQ fitted on DEV vectors, no labels) instead of the
fp16 t0 (1 KB) + int8 z3 (256 B) vectors.

The M2 score is s = cos(t0) + 0.5 cos(z3) - 0.5 r_t (CSLS, k = 50), exactly as make_cands.py.
Modes (each writes OUTDIR/<tag>.tsv, query<TAB>target best first, K per query):
  c{NB}_k{K}          codes only: Hamming similarity (scaled to the cosine range) - 0.5 r_t^code
  c{NB}_s{S}_k{K}     codes shortlist of S, then the exact M2 score on the shortlist only (the full vectors are
                      recomputed on the fly from the decoded structure for those S entries; t0 and z3 are deterministic
                      functions of the coordinates / 3Di, so recomputation gives the stored values bit for bit)
r_t (one scalar per entry, stored as 1 byte): 'exact' = mean of the 50 largest exact scores over the DB (as M2);
  '_rtc' = mean exact score of the 50 best of the entry's own code shortlist (computable at build time at 1 B scale).
Also writes OUTDIR/x1_recall.json: per mode, the fraction of the exact M2 top-K that the list keeps (TEST queries).
usage: x1_cands.py OUTDIR K"""
import sys, os, json, time, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
out, K = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
w, ca, ck = 0.5, 0.5, 50
names = [l.split("\t")[1].replace(".pdb", "") for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")]
dev = V.scope_split(); isdev = np.array([n in dev for n in names]); istest = ~isdev
t0 = V.scope_tier0(names)
zm = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz")
z3 = zm.transform(V.scope_3di(names))
X = np.hstack([t0, np.sqrt(w) * z3]).astype(np.float32)
N = len(names)
S = X @ X.T; np.fill_diagonal(S, -np.inf)
rt = np.sort(np.partition(S, -ck, axis=1)[:, -ck:], axis=1).mean(1)
SE = S - ca * rt[None, :]
ref = np.argsort(-SE, axis=1)[:, :K]


def write(tag, top):
    with open(f"{out}/{tag}.tsv.tmp", "w") as f:
        for i, n in enumerate(names):
            f.write("".join(f"{n}\t{names[j]}\n" for j in top[i]))
    os.replace(f"{out}/{tag}.tsv.tmp", f"{out}/{tag}.tsv")
    rec = float(np.mean([len(np.intersect1d(top[i], ref[i])) / K for i in np.where(istest)[0]]))
    return rec


res = {"K": K, "N": N, "modes": {}}
mu = X[isdev].mean(0); _, _, Vt = np.linalg.svd(X[isdev] - mu, full_matrices=False); Pm = Vt[:256].T
Xp = (X - mu) @ Pm; cq = np.percentile(np.abs(Xp[isdev]), 99.9); Xq = np.clip(np.round(Xp / cq * 127), -127, 127) * (cq / 127)
SP = (Xp @ Xq.T).astype(np.float32); np.fill_diagonal(SP, -np.inf)   # query side unquantized (as scale_recall pca*i8)
rtp = np.sort(np.partition(SP, -ck, axis=1)[:, -ck:], axis=1).mean(1)
top = np.argsort(-(SP - ca * rtp[None, :]), axis=1)[:, :K]
res["modes"][f"p256i8_k{K}"] = {"bytes_hot": 257, "recall_vs_exact": write(f"p256i8_k{K}", top), "rerank": 0}
for nb in (512, 256):
    t = time.time()
    itq = V.ITQ(nb).fit(X[isdev])
    B = np.where(itq.project(X) > 0, 1.0, -1.0).astype(np.float32)
    H = B @ B.T / nb; np.fill_diagonal(H, -np.inf)          # Hamming similarity in [-1, 1]
    # scale the Hamming similarity to the exact-score range (linear fit on DEV pairs; monotone, so ranking-neutral
    # except for how strongly the CSLS term acts)
    iu = np.where(isdev)[0][:2000]; h = H[np.ix_(iu, iu)].ravel(); s = S[np.ix_(iu, iu)].ravel(); ok = np.isfinite(h)
    a_, b_ = np.polyfit(h[ok], s[ok], 1); Hs = a_ * H + b_
    rtc_code = np.sort(np.partition(Hs, -ck, axis=1)[:, -ck:], axis=1).mean(1)
    top = np.argsort(-(Hs - ca * rtc_code[None, :]), axis=1)[:, :K]
    res["modes"][f"c{nb}_k{K}"] = {"bytes_hot": nb // 8 + 1, "recall_vs_exact": write(f"c{nb}_k{K}", top), "rerank": 0}
    for sl in (1500, 3000):
        short = np.argpartition(-(Hs - ca * rtc_code[None, :]), sl, axis=1)[:, :sl]   # CSLS-corrected code score
        sc = np.take_along_axis(S, short, 1)
        # r_t from the entry's own code shortlist (build-time, no all-pairs exact pass)
        rtc = np.sort(np.partition(sc, -ck, axis=1)[:, -ck:], axis=1).mean(1)
        for rtname, rr in (("", rt), ("_rtc", rtc)):
            e = sc - ca * rr[short]
            o = np.argsort(-e, axis=1)[:, :K]; top = np.take_along_axis(short, o, 1)
            tag = f"c{nb}_s{sl}{rtname}_k{K}"
            res["modes"][tag] = {"bytes_hot": nb // 8 + 1, "recall_vs_exact": write(tag, top), "rerank": sl}
        # rerank with a stored cold int8 PCA-256 copy of the M2 vector (256 B/entry on disk, read for the shortlist only)
        # instead of recomputing the exact vector; PCA fitted on DEV vectors
        e = np.take_along_axis(SP, short, 1) - ca * rtp[short]
        o = np.argsort(-e, axis=1)[:, :K]; top = np.take_along_axis(short, o, 1)
        tag = f"c{nb}_s{sl}_p256i8_k{K}"
        res["modes"][tag] = {"bytes_hot": nb // 8 + 1, "bytes_cold_extra": 256, "recall_vs_exact": write(tag, top), "rerank": sl}
    print(nb, {k: round(v["recall_vs_exact"], 4) for k, v in res["modes"].items() if k.startswith(f"c{nb}")}, "%.0fs" % (time.time() - t), flush=True)
json.dump(res, open(f"{out}/x1_recall.json", "w"), indent=1)
print("wrote", out)
