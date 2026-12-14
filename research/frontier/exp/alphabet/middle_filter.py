"""vq_256 asymmetric code score as a middle filter: recall of the stock final top-100 (stock --rescore3d)
when keeping the best N of the 1000 Stage-1 candidates by (a) code SW score, (b) stock full-precision SW
score (no rescoring), (c) Stage-1 cosine."""
import json, numpy as np
from alpha import *
from fit_codebooks import reconstruct
tsv = EXP / "hits" / "mf_vq256.tsv"
if not tsv.exists():
    V = reconstruct("vq_256", "all", True); db = write_db(EXP / "db" / "mf_vq256", V)
    H.search(db, tsv, qdb=H.Q_SUB_DB, rescore3d=False, threads=4); drop_db(db)
def ranked(p):
    h = H.read_zerop_hits(str(p)); return {q: [t for t, s in sorted(v, key=lambda x: -x[1])] for q, v in h.items()}
code = ranked(tsv); full = ranked(EXP / "base" / "asym_r0.tsv"); final = ranked(H.BASE / "baseline" / "sub_r3d1.tsv")
s = S(); idx = {n: i for i, n in enumerate(s.names)}
T0 = np.array(s.tier0, np.float32); T0 /= np.maximum(np.linalg.norm(T0, axis=1, keepdims=True), 1e-12)
out = {}
for N in (100, 200, 300, 500):
    for nm, R in (("code_vq256", code), ("stock_sw_r0", full), ("stage1_cos", None)):
        rec = []
        for q, fin in final.items():
            top = set(fin[:100])
            if R is None:
                cands = code[q]   # the same 1000 Stage-1 candidates
                c = np.array([idx[t] for t in cands]); sc = T0[c] @ T0[idx[q]]
                keep = set(np.array(cands)[np.argsort(-sc)[:N]])
            else:
                keep = set(R[q][:N])
            rec.append(len(top & keep) / max(len(top), 1))
        out[f"{nm}@{N}"] = float(np.mean(rec)); print(nm, N, round(np.mean(rec), 4), flush=True)
(EXP / "results" / "middle_filter.json").write_text(json.dumps(out, indent=1))
