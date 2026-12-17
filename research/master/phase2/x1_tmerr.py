"""X2: error of the 3D rescoring on lossy Calpha coordinates. For pairs present in both the control run (exact coordinates)
and a lossy run (same Stage-1 lists), compare the TM and lDDT columns of the engine output (query target score lddt tm).
usage: x1_tmerr.py OUT.json CONTROL_TAG LOSSY_TAG..."""
import sys, json, numpy as np
R = "/dev/shm/zerop_master/runs/"
def load(t):
    d = {}
    for l in open(R + t + ".tsv"):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 5: d[(p[0], p[1])] = (float(p[2]), float(p[3]), float(p[4]))
    return d
ref = load(sys.argv[2]); out = {"control": sys.argv[2], "runs": {}}
for t in sys.argv[3:]:
    try: d = load(t)
    except OSError: continue
    k = [x for x in d if x in ref]
    a = np.array([ref[x] for x in k]); b = np.array([d[x] for x in k])
    dtm = b[:, 2] - a[:, 2]; dl = b[:, 1] - a[:, 1]
    hi = a[:, 2] >= 0.5
    out["runs"][t] = {"pairs": len(k), "tm_mean_abs_err": float(np.abs(dtm).mean()), "tm_p95_abs_err": float(np.percentile(np.abs(dtm), 95)),
                      "tm_bias": float(dtm.mean()), "lddt_mean_abs_err": float(np.abs(dl).mean()),
                      "tm05_flip_rate": float(np.mean((a[:, 2] >= 0.5) != (b[:, 2] >= 0.5))),
                      "tm_mean_abs_err_tm_ge_0.5": float(np.abs(dtm[hi]).mean()) if hi.any() else None}
    print(t, out["runs"][t], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
