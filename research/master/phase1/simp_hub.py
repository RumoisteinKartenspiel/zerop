"""Architecture-simplification test A2 (owner 2026-12-17): CSLS-style hubness correction on zerop v2's own final scores,
  score'(q, t) = score(q, t) - a * r_t,   r_t = mean of the k largest scores of t's own search against the gallery
(self excluded), with M1's constants a = 0.5, k = 50 fixed (no tuning). r_t comes from an all-vs-all run of the same v2
binary and settings (here the existing 'every DB entry as query' TSV: the offline target self-search; at 1 B entries this
is one extra search per target, stored as 4 B per entry). Targets with fewer than k scored hits use the mean of what
they have; targets never searched get r_t = median. Only the order within each query's list changes (same hits).
usage: simp_hub.py IN.tsv OUT.tsv [A] [K] [--rt-from ALL_VS_ALL.tsv]"""
import sys, os, numpy as np, pandas as pd

args = sys.argv[1:]; rt_src = None
if "--rt-from" in args:
    i = args.index("--rt-from"); rt_src = args[i + 1]; del args[i:i + 2]
inp, out = args[0], args[1]; a = float(args[2]) if len(args) > 2 else 0.5; k = int(args[3]) if len(args) > 3 else 50
rd = lambda p: pd.read_csv(p, sep="\t", header=None, usecols=[0, 1, 2], names=["q", "t", "s"], dtype={"q": str, "t": str, "s": np.float64})
H = rd(inp); R = H if rt_src is None else rd(rt_src)
R = R[R.q != R.t]
rt = R.sort_values(["q", "s"], ascending=[True, False]).groupby("q", sort=False).head(k).groupby("q").s.mean()
med = float(rt.median())
H["s2"] = H.s - a * H.t.map(rt).fillna(med).to_numpy()
H = H.sort_values(["q", "s2"], ascending=[True, False], kind="stable")
H[["q", "t", "s2"]].to_csv(out + ".tmp", sep="\t", header=False, index=False, float_format="%.6g")
os.replace(out + ".tmp", out)
print(f"wrote {out}: {len(H)} hits, {H.q.nunique()} queries; r_t for {len(rt)} targets, mean {rt.mean():.4g}, median {med:.4g}")
