"""7.5M: effect of the 2 queries with no Foldseek hits (fs_exh_all) on P@k differences; per-query CI only."""
import numpy as np, pandas as pd
d = pd.read_csv("/home/noahh/frontier_testbed/zerop_master/verify/perquery_7.5M.tsv", sep="\t")
print(d[d["query"].isin(["d1qjla_", "d1zrua2"])].to_string())
e = d[~d["query"].isin(["d1qjla_", "d1zrua2"])]; rng = np.random.default_rng(0)
for m in ("ours_gp10k", "ours_km10k"):
    for k in (100, 1000):
        x = (e[f"{m}@{k}"] - e[f"fs_exh_all@{k}"]).values; b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        print(f"n={len(x)} {m}-fs @{k}: {x.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]  (fs P={e[f'fs_exh_all@{k}'].mean():.4f}, ours P={e[f'{m}@{k}'].mean():.4f})")
