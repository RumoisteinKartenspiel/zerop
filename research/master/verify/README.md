# Independent verification (06:39 UTC; Opus helper given only raw lists, truth files and scripts, not the conclusions)
Scripts and outputs copied from the work directory `verify/` (TM-align pair tables `ind*` not committed, 80 MB).
Findings (measured by the helper):
- Recomputed P@100 / P@1000 match ours exactly (0.5 M: 0.781 / 0.371 vs Foldseek exhaustive 0.740 / 0.360; 7.5 M: 0.945-0.948 /
  0.759-0.767 vs 0.923 / 0.747).
- **Baseline setting bug:** Foldseek exhaustive at 5 M, 7.5 M and hold-out B ran with `-e 10`, not the protocol's `-e inf`
  (0.5 M set A used `-e inf`). At 7.5 M 22 queries have < 1000 hits and 2 none. On the 278 complete queries the 7.5 M gain is
  P@100 +0.003..+0.005 (n.s.) and P@1000 -0.014 [-0.025, -0.004] (GPU union) / -0.007 (k-mer union). Rerun with `-e inf`:
  `jobs/p8_fs_exh_einf.sh` (cpu2 lane).
- No leak in the truth used for the tables (dense exhaustive 0p runs only). `truth_eval.py`'s `structure_tm0.5` variant does
  include pipeline lists (not used by the curve or hold-out tables; `structure_dense_only` is used at 0.5 M).
- Scorer bias: the 0p-TM truth scores every pair of our lists but leaves 14 % of Foldseek's top-1000 unscored (count as false);
  truth is also truncated (50,000-row cap still has TM >= 0.5 rows at the end for all queries).
- Independent TM-align truth (Foldseek TM-align mode, exact, top 1000 of every list, all 300 queries): 0.5 M ours ahead,
  significant (@100 +0.037, @1000 +0.043 by shorter chain; +0.021 / +0.014 by query length). 7.5 M on complete queries: small
  lead by shorter chain (+0.007..+0.013), none by query length.
- `fs_scale/fs_exh_500000.tsv` has wrong AFDB names (header bug); only `fs_fixed/fs_exh_500000.tsv` is valid (the one used).
