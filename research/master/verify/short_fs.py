"""7.5M: Foldseek exhaustive (-e 10) lists shorter than k; P@k diff restricted to queries where fs list >= k."""
import collections, numpy as np, pandas as pd
n = collections.Counter()
for l in open("/dev/shm/zerop_master/fs_scale/fs_exh_all.tsv"):
    p = l.split("\t", 2)
    if p[0] != p[1]: n[p[0].replace(".pdb", "")] += 1
d = pd.read_csv("/home/noahh/frontier_testbed/zerop_master/verify/perquery_7.5M.tsv", sep="\t"); d["fslen"] = [n.get(q, 0) for q in d["query"]]
rng = np.random.default_rng(0)
for k in (100, 1000):
    e = d[d.fslen >= k]; print(f"k={k}: queries with fs list < k: {(d.fslen < k).sum()}")
    for m in ("ours_gp10k", "ours_km10k"):
        x = (e[f"{m}@{k}"] - e[f"fs_exh_all@{k}"]).values; b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        print(f"  n={len(x)} {m}-fs @{k}: {x.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]")
