"""Architecture-simplification test A1 (owner 2026-12-17): Stage-1 candidate lists for zerop v2's own CPU engine
(sw_fast_0p_mmap --cands-tsv), built in v2's own Stage-1 space (the DB's .tier0_fp16, cosine) with an optional CSLS
hubness correction  s'(q,t) = cos(q,t) - a * r_t,  r_t = mean of the k largest cosines of target t to the other DB
entries (computed from the database itself, no labels; M1's constants a = 0.5, k = 50 fixed, not tuned).
a = 0 gives the control list (plain top-K cosine = v2's default Stage 1), so control vs CSLS differ only in the list.
Self is excluded (v2 convention: same name skipped). Ties broken by target index (stable).
usage: simp_cands.py DB_PREFIX OUT_TSV K A [CK] [--queries names.txt]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_afdb_db import read_meta

args = [a for a in sys.argv[1:]]
qfile = None
if "--queries" in args:
    i = args.index("--queries"); qfile = args[i + 1]; del args[i:i + 2]
pre, out, K, a = args[0], args[1], int(args[2]), float(args[3]); ck = int(args[4]) if len(args) > 4 else 50
names, Ls = read_meta(pre); names = [n.decode() for n in names]
T = np.fromfile(pre + ".tier0_fp16", np.float16).reshape(len(names), -1).astype(np.float32)
nrm = np.linalg.norm(T, axis=1, keepdims=True); T = T / np.maximum(nrm, 1e-12)
idx = {n: i for i, n in enumerate(names)}
qi = np.arange(len(names)) if qfile is None else np.array([idx[x] for x in open(qfile).read().split()])
rt = np.zeros(len(names), np.float32)
B = 4096
if a:
    for i in range(0, len(names), B):
        S = T[i:i + B] @ T.T; S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -np.inf
        rt[i:i + B] = np.partition(S, -ck, axis=1)[:, -ck:].mean(1)
with open(out + ".tmp", "w") as f:
    for i in range(0, len(qi), B):
        q = qi[i:i + B]; S = T[q] @ T.T - a * rt[None, :]; S[np.arange(len(q)), q] = -np.inf
        top = np.argpartition(-S, K, axis=1)[:, :K]
        for r, j in enumerate(q):
            o = top[r][np.lexsort((top[r], -S[r, top[r]]))]
            f.write("".join(f"{names[j]}\t{names[t]}\n" for t in o))
os.replace(out + ".tmp", out)
if a: rt.tofile(out + ".rt.f32")
print("wrote", out, len(qi), "queries; rt mean", float(rt.mean()))
