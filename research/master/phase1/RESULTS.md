# Phase 1: does the shortlist survive scale? (status: gate FAILED, decided 2026-12-15; 7.5 M / clusters / big budgets / two-level numbers being added)

All numbers measured on SCOPe40 TEST-fold queries (7,814), recall of exclusive SCOPe positives (family / superfamily
excl. family / fold excl. superfamily) within the top B of the Stage-1 ranking. Distractors: nested random subsets
of the AFDB50 sample (`data/afdb50_sample`, 7.50 M entries, v6 models). Every fitted part (3Di vector model, ITQ
rotation, PCA basis, PQ codebooks) is trained on SCOPe DEV folds (+ 100k AFDB entries for PQ/PCA where noted).
Scripts: `scope_recall.py` (1a), `scale_recall.py` (1b), `contam.py` (1c), `extrap.py`, `summarize.py`.

## 1a. Plain SCOPe40 (11,202 entries), recall @1000 / @5000

| design | bytes/entry | recall @1000 | recall @5000 |
|---|---|---|---|
| t0 (stock 0p) | 1024 | 0.924/0.773/0.583 (= gate reference) | 0.990/0.965/0.916 |
| t0 + CSLS | 1024 | 0.948/0.816/0.661 | 0.994/0.976/0.945 |
| z3 alone | 256 | 0.932/0.809/0.652 | 0.995/0.983/0.975 |
| t0 + 0.5 z3 (summed) | 1280 | 0.960/0.854/0.698 | 0.997/0.985/0.975 |
| t0 + 0.5 z3 + CSLS | 1280 | 0.971/0.886/0.763 | 0.997/0.988/0.980 |
| ITQ-512 asym + CSLS | 64 | 0.969/0.879/0.761 | 0.997/0.986/0.980 |
| ITQ-256 asym + CSLS | 32 | 0.965/0.870/0.752 | 0.996/0.986/0.979 |

The 3Di vector carries independent signal; CSLS (hubness correction) adds more; 64-B sign codes with asymmetric
scoring lose almost nothing. Cα-only 3Di: 0.971/0.884/0.762 (89 % letter agreement with full-backbone 3Di).

## 1b. With AFDB distractors (recall @1000 / @5000)

<!--TABLE_1B-->
| design | B/entry | N (entries) | recall @1000 | recall @5000 |
|---|---|---|---|---|
| sum0.5 | 1280 | 11,202 | 0.960/0.854/0.698 | 0.997/0.985/0.975 |
| sum0.5 | 1280 | 511,202 | 0.823/0.565/0.284 | 0.902/0.733/0.498 |
| sum0.5 (AFDB-Clusters reps) | 1280 | 1,607,181 | 0.786/0.490/0.189 | 0.861/0.652/0.371 |
| sum0.5 | 1280 | 2,011,202 | 0.753/0.434/0.152 | 0.839/0.599/0.327 |
| sum0.5 | 1280 | 5,011,202 | 0.689/0.341/0.093 | 0.795/0.507/0.223 |
| sum0.5 | 1280 | 7,514,970 | 0.657/0.302/0.072 | 0.773/0.468/0.183 |
| sum0.5+csls | 1280 | 11,202 | 0.971/0.884/0.771 | 0.997/0.988/0.981 |
| sum0.5+csls | 1280 | 511,202 | 0.873/0.641/0.355 | 0.935/0.796/0.598 |
| sum0.5+csls (AFDB-Clusters reps) | 1280 | 1,607,181 | 0.840/0.565/0.250 | 0.904/0.723/0.459 |
| sum0.5+csls | 1280 | 2,011,202 | 0.815/0.517/0.211 | 0.889/0.683/0.420 |
| sum0.5+csls | 1280 | 5,011,202 | 0.758/0.415/0.125 | 0.853/0.593/0.300 |
| sum0.5+csls | 1280 | 7,514,970 | 0.728/0.372/0.101 | 0.833/0.552/0.251 |
| sum0.5-itq512a | 64 | 11,202 | 0.943/0.815/0.671 | 0.996/0.982/0.976 |
| sum0.5-itq512a | 64 | 511,202 | 0.765/0.488/0.263 | 0.863/0.671/0.472 |
| sum0.5-itq512a (AFDB-Clusters reps) | 64 | 1,607,181 | 0.711/0.413/0.177 | 0.809/0.574/0.345 |
| sum0.5-itq512a | 64 | 2,011,202 | 0.675/0.360/0.142 | 0.783/0.523/0.304 |
| sum0.5-itq512a | 64 | 5,011,202 | 0.601/0.280/0.086 | 0.728/0.434/0.210 |
| sum0.5-itq512a | 64 | 7,514,970 | 0.566/0.248/0.067 | 0.700/0.394/0.174 |
| sum0.5-itq512a+csls | 64 | 11,202 | 0.970/0.886/0.781 | 0.997/0.987/0.983 |
| sum0.5-itq512a+csls | 64 | 511,202 | 0.852/0.609/0.347 | 0.923/0.775/0.578 |
| sum0.5-itq512a+csls (AFDB-Clusters reps) | 64 | 1,607,181 | 0.807/0.523/0.237 | 0.887/0.690/0.444 |
| sum0.5-itq512a+csls | 64 | 2,011,202 | 0.779/0.473/0.201 | 0.869/0.649/0.408 |
| sum0.5-itq512a+csls | 64 | 5,011,202 | 0.713/0.372/0.117 | 0.824/0.552/0.289 |
| sum0.5-itq512a+csls | 64 | 7,514,970 | 0.679/0.333/0.094 | 0.802/0.511/0.246 |
| sum0.5-pca128i8+csls | 128 | 11,202 | 0.965/0.874/0.760 | 0.996/0.987/0.978 |
| sum0.5-pca128i8+csls | 128 | 511,202 | 0.859/0.636/0.385 | 0.931/0.803/0.629 |
| sum0.5-pca128i8+csls (AFDB-Clusters reps) | 128 | 1,607,181 | 0.823/0.562/0.280 | 0.896/0.730/0.492 |
| sum0.5-pca128i8+csls | 128 | 2,011,202 | 0.794/0.509/0.241 | 0.879/0.684/0.452 |
| sum0.5-pca128i8+csls | 128 | 5,011,202 | 0.730/0.409/0.152 | 0.837/0.592/0.336 |
| sum0.5-pca128i8+csls | 128 | 7,514,970 | 0.698/0.364/0.121 | 0.817/0.547/0.288 |
| sum0.5-pq128+csls | 128 | 11,202 | 0.965/0.872/0.750 | 0.996/0.987/0.978 |
| sum0.5-pq128+csls | 128 | 511,202 | 0.858/0.613/0.348 | 0.926/0.781/0.589 |
| sum0.5-pq128+csls (AFDB-Clusters reps) | 128 | 1,607,181 | 0.815/0.534/0.232 | 0.891/0.703/0.452 |
| sum0.5-pq128+csls | 128 | 2,011,202 | 0.787/0.480/0.195 | 0.874/0.657/0.408 |
| sum0.5-pq128+csls | 128 | 5,011,202 | 0.722/0.379/0.118 | 0.831/0.561/0.281 |
| sum0.5-pq128+csls | 128 | 7,514,970 | 0.687/0.335/0.095 | 0.809/0.517/0.234 |
| t0 | 1024 | 11,202 | 0.924/0.773/0.583 | 0.990/0.966/0.916 |
| t0 | 1024 | 511,202 | 0.781/0.487/0.238 | 0.864/0.654/0.427 |
| t0 (AFDB-Clusters reps) | 1024 | 1,607,181 | 0.742/0.421/0.161 | 0.821/0.568/0.318 |
| t0 | 1024 | 2,011,202 | 0.711/0.375/0.131 | 0.797/0.520/0.280 |
| t0 | 1024 | 5,011,202 | 0.653/0.302/0.079 | 0.752/0.440/0.192 |
| t0 | 1024 | 7,514,970 | 0.624/0.270/0.062 | 0.731/0.405/0.159 |
| t0+csls | 1024 | 11,202 | 0.947/0.808/0.666 | 0.994/0.975/0.946 |
| t0+csls | 1024 | 511,202 | 0.831/0.559/0.299 | 0.903/0.722/0.520 |
| t0+csls (AFDB-Clusters reps) | 1024 | 1,607,181 | 0.797/0.491/0.208 | 0.869/0.642/0.389 |
| t0+csls | 1024 | 2,011,202 | 0.776/0.451/0.181 | 0.851/0.600/0.358 |
| t0+csls | 1024 | 5,011,202 | 0.724/0.369/0.116 | 0.811/0.516/0.256 |
| t0+csls | 1024 | 7,514,970 | 0.698/0.334/0.091 | 0.792/0.481/0.216 |
<!--/TABLE_1B-->

r_t from a sample: CSLS uses the mean of the 5 largest similarities to a fixed random 20,000-entry reference sample
(0.4 % of 5 M). On plain SCOPe it equals the full k = 50 version (0.971/0.884/0.771 vs 0.971/0.886/0.763), and at
5 M it still adds +0.07 superfamily recall @1000: the sampled r_t works.

## Extrapolation to 54 M (recall linear in log10 N, fit over 0.5-5/7.5 M)

<!--TABLE_EXTRAP-->
| method | budget | level | N (M): recall | slope per x10 | @54 M |
|---|---|---|---|---|---|
| sum0.5+csls | 1000 | family | 0.5: 0.873, 2.0: 0.815, 5.0: 0.758, 7.5: 0.728 | -0.123 | 0.629 |
| sum0.5+csls | 1000 | superfamily | 0.5: 0.641, 2.0: 0.517, 5.0: 0.415, 7.5: 0.372 | -0.231 | 0.177 |
| sum0.5+csls | 1000 | fold | 0.5: 0.355, 2.0: 0.211, 5.0: 0.125, 7.5: 0.101 | -0.221 | 0.000 |
| sum0.5+csls | 5000 | family | 0.5: 0.935, 2.0: 0.889, 5.0: 0.853, 7.5: 0.833 | -0.086 | 0.762 |
| sum0.5+csls | 5000 | superfamily | 0.5: 0.796, 2.0: 0.683, 5.0: 0.593, 7.5: 0.552 | -0.208 | 0.378 |
| sum0.5+csls | 5000 | fold | 0.5: 0.598, 2.0: 0.420, 5.0: 0.300, 7.5: 0.251 | -0.298 | 0.000 |
| sum0.5-itq512a+csls | 1000 | family | 0.5: 0.852, 2.0: 0.779, 5.0: 0.713, 7.5: 0.679 | -0.147 | 0.559 |
| sum0.5-itq512a+csls | 1000 | superfamily | 0.5: 0.609, 2.0: 0.473, 5.0: 0.372, 7.5: 0.333 | -0.237 | 0.130 |
| sum0.5-itq512a+csls | 1000 | fold | 0.5: 0.347, 2.0: 0.201, 5.0: 0.117, 7.5: 0.094 | -0.220 | 0.000 |
| sum0.5-itq512a+csls | 5000 | family | 0.5: 0.923, 2.0: 0.869, 5.0: 0.824, 7.5: 0.802 | -0.103 | 0.717 |
| sum0.5-itq512a+csls | 5000 | superfamily | 0.5: 0.775, 2.0: 0.649, 5.0: 0.552, 7.5: 0.511 | -0.227 | 0.319 |
| sum0.5-itq512a+csls | 5000 | fold | 0.5: 0.578, 2.0: 0.408, 5.0: 0.289, 7.5: 0.246 | -0.287 | 0.000 |
| sum0.5-pca128i8+csls | 1000 | family | 0.5: 0.859, 2.0: 0.794, 5.0: 0.730, 7.5: 0.698 | -0.137 | 0.588 |
| sum0.5-pca128i8+csls | 1000 | superfamily | 0.5: 0.636, 2.0: 0.509, 5.0: 0.409, 7.5: 0.364 | -0.233 | 0.169 |
| sum0.5-pca128i8+csls | 1000 | fold | 0.5: 0.385, 2.0: 0.241, 5.0: 0.152, 7.5: 0.121 | -0.229 | 0.000 |
| sum0.5-pca128i8+csls | 5000 | family | 0.5: 0.931, 2.0: 0.879, 5.0: 0.837, 7.5: 0.817 | -0.098 | 0.736 |
| sum0.5-pca128i8+csls | 5000 | superfamily | 0.5: 0.803, 2.0: 0.684, 5.0: 0.592, 7.5: 0.547 | -0.218 | 0.365 |
| sum0.5-pca128i8+csls | 5000 | fold | 0.5: 0.629, 2.0: 0.452, 5.0: 0.336, 7.5: 0.288 | -0.293 | 0.035 |
| t0 | 1000 | family | 0.5: 0.781, 2.0: 0.711, 5.0: 0.653, 7.5: 0.624 | -0.133 | 0.515 |
| t0 | 1000 | superfamily | 0.5: 0.487, 2.0: 0.375, 5.0: 0.302, 7.5: 0.270 | -0.186 | 0.110 |
| t0 | 1000 | fold | 0.5: 0.238, 2.0: 0.131, 5.0: 0.079, 7.5: 0.062 | -0.152 | 0.000 |
| t0 | 5000 | family | 0.5: 0.864, 2.0: 0.797, 5.0: 0.752, 7.5: 0.731 | -0.114 | 0.634 |
| t0 | 5000 | superfamily | 0.5: 0.654, 2.0: 0.520, 5.0: 0.440, 7.5: 0.405 | -0.213 | 0.220 |
| t0 | 5000 | fold | 0.5: 0.427, 2.0: 0.280, 5.0: 0.192, 7.5: 0.159 | -0.232 | 0.000 |
<!--/TABLE_EXTRAP-->

## 1c. Contamination: AFDB "distractors" that are homologs

<!--TABLE_1C-->
| Stage 1 | N | AFDB entries in top 1000 with TM ≥ 0.5 | recall @100 / @1000 / @5000 plain | same, likely homologs removed |
|---|---|---|---|---|
| sum0.5+csls@500000 family | | 12.5% | 0.707 / 0.856 / 0.925 | 0.749 / 0.867 / 0.925 |
| sum0.5+csls@500000 superfamily | | 12.5% | 0.395 / 0.648 / 0.803 | 0.443 / 0.665 / 0.803 |
| sum0.5+csls@500000 fold | | 12.5% | 0.066 / 0.314 / 0.551 | 0.080 / 0.328 / 0.551 |
| sum0.5+csls@all family | | 36.1% | 0.466 / 0.702 / 0.817 | 0.611 / 0.761 / 0.817 |
| sum0.5+csls@all superfamily | | 36.1% | 0.185 / 0.393 / 0.559 | 0.301 / 0.454 / 0.559 |
| sum0.5+csls@all fold | | 36.1% | 0.010 / 0.073 / 0.216 | 0.019 / 0.093 / 0.216 |
| t0@500000 family | | 9.3% | 0.594 / 0.740 / 0.839 | 0.630 / 0.744 / 0.839 |
| t0@500000 superfamily | | 9.3% | 0.288 / 0.492 / 0.644 | 0.325 / 0.498 / 0.644 |
| t0@500000 fold | | 9.3% | 0.043 / 0.194 / 0.371 | 0.054 / 0.202 / 0.371 |
| t0@all family | | 28.4% | 0.412 / 0.587 / 0.691 | 0.512 / 0.628 / 0.691 |
| t0@all superfamily | | 28.4% | 0.128 / 0.287 / 0.419 | 0.217 / 0.326 / 0.419 |
| t0@all fold | | 28.4% | 0.005 / 0.046 / 0.125 | 0.010 / 0.061 / 0.125 |

End to end, `sum0.5+csls@500000` (shortlist K, then 0p alignment + 3D rescoring; recall in the final top 100 / 300 / 1000):
- K = 1000: family 0.750 / 0.820 / 0.856; superfamily 0.447 / 0.580 / 0.648; fold 0.077 / 0.182 / 0.314
- K = 2000: family 0.748 / 0.832 / 0.878; superfamily 0.436 / 0.594 / 0.695; fold 0.074 / 0.192 / 0.370
- K = 5000: family 0.755 / 0.849 / 0.913; superfamily 0.429 / 0.601 / 0.740; fold 0.057 / 0.169 / 0.397

End to end, `sum0.5+csls@all` (shortlist K, then 0p alignment + 3D rescoring; recall in the final top 100 / 300 / 1000):
- K = 1000: family 0.447 / 0.615 / 0.702; superfamily 0.174 / 0.287 / 0.393; fold 0.011 / 0.025 / 0.073
- K = 2000: family 0.443 / 0.619 / 0.733; superfamily 0.171 / 0.274 / 0.417; fold 0.013 / 0.027 / 0.080
- K = 5000: family 0.419 / 0.606 / 0.742; superfamily 0.163 / 0.262 / 0.432; fold 0.011 / 0.026 / 0.078

End to end, `t0@500000` (shortlist K, then 0p alignment + 3D rescoring; recall in the final top 100 / 300 / 1000):
- K = 1000: family 0.678 / 0.728 / 0.740; superfamily 0.378 / 0.463 / 0.492; fold 0.056 / 0.127 / 0.194
- K = 2000: family 0.703 / 0.757 / 0.780; superfamily 0.392 / 0.495 / 0.546; fold 0.055 / 0.146 / 0.254
- K = 5000: family 0.722 / 0.798 / 0.835; superfamily 0.407 / 0.537 / 0.622; fold 0.055 / 0.156 / 0.291

End to end, `t0@all` (shortlist K, then 0p alignment + 3D rescoring; recall in the final top 100 / 300 / 1000):
- K = 1000: family 0.431 / 0.543 / 0.587; superfamily 0.165 / 0.227 / 0.287; fold 0.006 / 0.022 / 0.046
- K = 2000: family 0.443 / 0.560 / 0.612; superfamily 0.176 / 0.246 / 0.323; fold 0.006 / 0.015 / 0.053
- K = 5000: family 0.443 / 0.578 / 0.642; superfamily 0.165 / 0.252 / 0.350; fold 0.007 / 0.016 / 0.056
<!--/TABLE_1C-->

## Fallbacks

- **Two-level index** (plan's fallback): coarse 64 B ITQ-512 sign codes (or 128 B PCA int8) + r_t over all entries,
  top 0.1 % (≥ 5,000) reranked with the full summed vector. Its recall is bounded by the full vector's, so it
  solves the bytes/entry condition, not the recall drop. Measured: <!--TABLE_2LVL-->
pending
<!--/TABLE_2LVL-->
- **Several vectors per protein** (3Di windows of 120 residues, stride 60, max-pooled; t0 stays global), tested
  once as the coordinator asked (300 TEST queries, 0.5 M; `phase1/multivec.py`). SCOPe-label recall @100 / @1000
  (measured): global 0.709/0.856 fam, 0.395/0.648 sf, 0.065/0.313 fold; multi-vector 0.682/0.840, 0.376/0.613,
  0.056/0.279, i.e. worse, as argued: windows can only add high-scoring windows of long AFDB proteins.
  Structure-truth result: see 1d.

## Gate decision ( 2026-12-15)

Gate: one design at ≤ 128 B/entry whose recall at 5 M distractors (budget 1000) is at least stock 0p's recall on
plain SCOPe40 (TEST: 0.924/0.773/0.583). **Failed by every design, also at budget 5000 and with full-precision
vectors**: best ≤ 128 B design (PCA-128 int8 + CSLS) at 5 M: 0.730/0.409/0.152 @1000, 0.837/0.592/0.336 @5000;
full summed vector + CSLS (1,280 B): 0.758/0.415/0.125 @1000. The contamination check does not rescue it: at 0.5 M,
9-13 % of the AFDB entries in a top-1000 list are likely homologs (TM ≥ 0.5, all pairs aligned by 0p) and removing
them raises recall@1000 by at most 0.02; at 7.5 M the share grows (t0: 28 %, ours: 36 %) and removing them raises superfamily recall@1000 from
0.287 to 0.326 (0p) and from 0.393 to 0.454 (ours), still far below 0.773. Extrapolated to 54 M (linear in log N), superfamily recall @1000
would be about 0.18 for the summed vector and 0.11 for 0p's vector.

What does survive: at every N our Stage 1 keeps clearly more positives than 0p's (superfamily @1000: +0.15 at
0.5 M, +0.14 at 2 M, +0.11 at 5 M), and end to end (shortlist + 0p alignment and rescoring, 300 TEST queries,
0.5 M distractors) ours puts more positives in the final top 100 at K = 1000: 0.750/0.447/0.077 vs
0.678/0.378/0.056 for 0p. Alignment + rescoring moves shortlisted positives up (0p, family: 0.594 in the
Stage-1 top 100 → 0.678 in the final top 100), and a longer shortlist is recovered almost fully by it (0p, final
top 1000 from K = 5000: 0.835/0.622/0.291 vs 0.740/0.492/0.194 from K = 1000): the loss is in Stage 1.

Plan adaptation (PROGRESS.md):
1. Index design: two-level (64 B sign codes + r_t over all entries, full vectors for the top 0.1 %), as the plan's
   fallback; the ≤ 128 B target holds for the in-memory index, the full vectors (1.28 kB/entry) live on disk.
   Its recall equals the full vector's (p1d_twolevel), so the recall statement is the full vector's.
2. Scale claims are made relative to 0p and Foldseek on the same distractor sets (Foldseek at 0.5 M and 7.5 M:
   p8_fs_scale), not against plain-SCOPe recall. The search paper states the Stage-1 recall loss at scale as a
   limitation shared with 0p and quantifies it (Fig. 2).
3. Sensitive mode at scale = larger shortlist (budgets to 50k measured in p1b_big_budgets).
4. Most valuable next step: a learned Stage-1 embedding (trained fold-disjoint on DEV, e.g. contrastive on 0p's
   per-residue features), since every hand-built vector loses positives at the same log-linear rate.
5. Multi-vector (per window): not tested; cannot help this metric by construction (see Fallbacks).

## 1d. Directions after the gate (in progress; coordinator directions 1-4)

Foldseek d609cff on the same 300 TEST queries and the same distractors (measured; recall of SCOPe positives in
the final list @100 / @300 / @1000; 16 threads on the shared machine, load 40-48):

| Tool, N | family | superfamily | fold | time / query |
|---|---|---|---|---|
| Foldseek default, 0.5 M | 0.547 / 0.631 / 0.668 | 0.215 / 0.309 / 0.336 | 0.010 / 0.024 / 0.050 | 37 ms |
| Foldseek exhaustive, 0.5 M | 0.627 / 0.779 / 0.889 | 0.274 / 0.446 / 0.624 | 0.013 / 0.049 / 0.140 | 2.7 s |
| 0p (t0 K1000 + 0p), 0.5 M | 0.678 / 0.728 / 0.740 | 0.378 / 0.463 / 0.492 | 0.056 / 0.127 / 0.194 | |
| ours (K1000 + 0p), 0.5 M | 0.750 / 0.820 / 0.856 | 0.447 / 0.580 / 0.648 | 0.077 / 0.182 / 0.314 | |
| Foldseek default, 5 M | 0.249 / 0.382 / 0.451 | 0.058 / 0.116 / 0.166 | 0.000 / 0.001 / 0.003 | 268 ms |
| Foldseek default, 7.5 M | 0.205 / 0.326 / 0.408 | 0.056 / 0.088 / 0.143 | 0.000 / 0.001 / 0.002 | 364 ms |
| Foldseek exhaustive (-e 10), 7.5 M | 0.237 / 0.394 / 0.572 | 0.070 / 0.104 / 0.214 | 0.000 / 0.001 / 0.007 | 9.1 s |
| 0p (t0 K1000 + 0p), 7.5 M | 0.431 / 0.543 / 0.587 | 0.165 / 0.227 / 0.287 | 0.006 / 0.022 / 0.046 | |
| ours (K1000 + 0p), 7.5 M | 0.447 / 0.615 / 0.702 | 0.174 / 0.287 / 0.393 | 0.011 / 0.025 / 0.073 | |

Foldseek's default prefilter already keeps 1000 targets per query (--max-seqs 1000 gave the identical result at 7.5 M).
The 0.5 M exhaustive run used -e inf; at 7.5 M -e 10 (with -e inf the output would not fit the RAM disk). With SCOPe labels every AFDB homolog counts as a miss; the structure-truth
column (TM ≥ 0.5 by exhaustive 0p alignment over the 0.5 M subset) is added below when p1g finishes.

Direction 2 (learned Stage-1 map, AFDB-only TM labels; `phase1/traindata.py`, `phase1/train_mlp.py`): v1 (PCA
start) and v2 (residual, identity start) both fit the AFDB pairs (held-out contrastive loss 2.2 vs 5.5 for the
summed vector) but lose SCOPe-label recall (plain SCOPe TEST @1000, superfamily: v1 0.547, v2 0.590 vs 0.886;
0.5 M: v1 0.482, v2 0.418 vs 0.641; v1 at 5 M: 0.333 vs 0.415, fold +0.043). v3 (epoch chosen on DEV labels)
queued. Fusion instead of replacement (score = cos_sum + beta cos_v3, beta chosen on DEV at 0.5 M: 1.0 of {0.25, 0.5, 1.0}):
TEST superfamily recall@1000 plain SCOPe 0.886 vs 0.884, 0.5 M 0.650 vs 0.641, 5 M 0.421 vs 0.415: a small, consistent gain
with no loss on plain SCOPe. <!--DIR2-->

### Direction 1: a middle stage (vector top K1 -> cheap score over all K1 -> top 1000 -> existing stages)

Measured, 300 TEST queries, SCOPe40 + 0.5 M AFDB; final recall @100 / @300 / @1000 (SCOPe labels):

| Pipeline | family | superfamily | fold | middle-stage cost / query |
|---|---|---|---|---|
| ours, plain K1000 | 0.750 / 0.820 / 0.856 | 0.447 / 0.580 / 0.648 | 0.077 / 0.182 / 0.314 | — |
| ours, K1 10k, int8 SW middle | 0.739 / 0.845 / 0.908 | 0.413 / 0.589 / 0.715 | 0.051 / 0.156 / 0.335 | 25 ms (42 GCUPS) |
| ours, K1 50k, int8 SW middle | 0.721 / 0.843 / 0.908 | 0.369 / 0.560 / 0.692 | 0.035 / 0.114 / 0.266 | 128 ms |
| 0p t0, plain K1000 | 0.678 / 0.728 / 0.740 | 0.378 / 0.463 / 0.492 | 0.056 / 0.127 / 0.194 | — |
| 0p t0, K1 10k, SW middle | 0.732 / 0.815 / 0.859 | 0.418 / 0.566 / 0.664 | 0.053 / 0.151 / 0.287 | 30 ms |
| ours, K1 10k, ungapped diagonal (no 3D) | 0.613 / 0.723 / 0.828 | 0.263 / 0.381 / 0.547 | 0.012 / 0.046 / 0.150 | 2.1 ms (230 G cells/s) |
| ours, K1 50k, ungapped diagonal (no 3D) | 0.553 / 0.677 / 0.776 | 0.214 / 0.322 / 0.443 | 0.007 / 0.021 / 0.081 | 8.1 ms (294 G cells/s) |

The middle stage's cost per query depends on K1, not on N. Ungapped best-diagonal scoring (`phase1/ungapped.py`,
3Di matrix x2 + BLOSUM62, one warp per pair) is fast but ranks worse than the vector itself. Middle-score variants
(length-normalised SW, rank fusion with the vector) were fixed in advance and chosen on 300 DEV queries by superfamily
recall@1000 of the final list (`phase1/middle2.py`). DEV, ours: K1 10k vector order 0.593, raw SW 0.751, **SW/sqrt(min L)
0.761**, rank fusion 0.745, fusion with normalised SW 0.755; K1 50k 0.750 / 0.763 / 0.748 / 0.757. Chosen: SW/sqrt(min L)
with K1 = 10k (ties 50k at a fifth of the cost). TEST:

| Pipeline (TEST, 0.5 M) | family | superfamily | fold |
|---|---|---|---|
| ours, plain K1000 | 0.750 / 0.820 / 0.856 | 0.447 / 0.580 / 0.648 | 0.077 / 0.182 / 0.314 |
| ours, K1 10k, SW/sqrt(min L) middle (chosen on DEV) | 0.741 / 0.849 / 0.914 | 0.418 / 0.597 / **0.737** | 0.052 / 0.160 / 0.375 |
| 0p t0, K1 10k, same middle | 0.732 / 0.813 / 0.858 | 0.418 / 0.574 / 0.676 | 0.055 / 0.159 / 0.310 |
| Foldseek exhaustive (2.7 s/query, 16 CPU threads) | 0.627 / 0.779 / 0.889 | 0.274 / 0.446 / 0.624 | 0.013 / 0.049 / 0.140 |

The middle stage adds +0.089 superfamily and +0.061 fold recall at 1000 for ~25 ms/query of SW on one A40; it loses 0.03
at top 100 on SCOPe labels (AFDB entries with better structural scores move above SCOPe positives).

**At 5 M distractors** (measured 2026-12-15 21:17, `jobs/p1m5_middle_5M`, `phase1/middle2_test_*_5M_K10000.json`;
1.42 M candidate union expanded on disk, middle score fixed on DEV at 0.5 M, 300 TEST queries):

| Pipeline (TEST, SCOPe40 + 5 M AFDB) | family | superfamily | fold |
|---|---|---|---|
| ours, plain K1000 (vector top 1000 -> 3D) | 0.519 / 0.663 / 0.742 | 0.199 / 0.330 / 0.433 | 0.014 / 0.033 / 0.089 |
| ours, K1 10k, SW/sqrt(min L) middle | 0.467 / 0.647 / 0.770 | 0.174 / 0.292 / **0.484** | 0.010 / 0.030 / 0.095 |
| 0p t0, plain K1000 | 0.476 / 0.567 / 0.609 | 0.184 / 0.261 / 0.321 | 0.007 / 0.028 / 0.058 |
| 0p t0, K1 10k, same middle | 0.486 / 0.624 / 0.694 | 0.184 / 0.293 / 0.406 | 0.010 / 0.021 / 0.074 |
| Foldseek default (268 ms/query) | – | 0.058 / 0.116 / 0.166 | – |

Middle-stage SW cost at 5 M: 7.6 s for 300 queries x 10k candidates = 25 ms/query (42 GCUPS), the same as at 0.5 M,
since it depends on K1 only. The gain at 1000 holds (+0.051 superfamily over our plain list, +0.163 over 0p, +0.32
over Foldseek default), but on SCOPe labels top-100/300 recall drops: AFDB entries with high SW scores outrank SCOPe
positives (these are often true structural homologs, see direction 4). Rank fusion (rrfn) is 0.488 at 1000 on TEST
but was not chosen on DEV, so the chosen number stays 0.484. Estimated 54 M cost (not measured end to end): Stage-1 scan ~2 ms
(phase 3) + middle SW 25.6 ms + 3D of 1000 ungated AFDB-sized entries 15.5 ms (both measured on GPU 6 alone, phase 8) ≈ 44 ms/query on one A40.

**WCCN Stage 1 + middle stage at 5 M** (measured 22:23, `jobs/p1w_wccn_5M.sh`, TEST, superfamily @100 / 300 / 1000):
WCCN plain (vector top 1000 -> 3D) 0.180 / 0.312 / 0.464; WCCN + middle 0.161 / 0.269 / 0.473 (ours + middle 0.484,
ours plain 0.433). The two gains do not add up: WCCN already moves many positives into the vector top 1000, and the
SW middle score then reshuffles them below AFDB entries. At 5 M the best label-based pipeline at 1000 is ours + middle
(0.484), the best at 100/300 is ours plain (0.199 / 0.330). The learned MLP maps from 40k AFDB queries (v4/v5, chosen on
DEV) reach 0.430 / 0.418 superfamily recall@1000 at 5 M (vector only), below WCCN (0.445).

**Two truths after fixing Foldseek's AFDB names (measured 2026-12-15 22:33, `phase1/truth/two_truths.json`; 300 TEST
queries, 0.5 M).** Foldseek's 0.5 M lists had wrong AFDB target names (header DB not subset, see phase 8); after the fix
(`phase8/fs_fix_names.py`) Foldseek TM and 0p TM on the same pairs correlate at 0.69 (exhaustive) / 0.85 (default),
against 0.03 / 0.01 before. Structure truth = union of TM >= 0.5 (0p) over the dense 10k run and every aligned list
(1,728 per query on average; the 50k-deep dense run is still running). Structure-truth recall in the final top 100 / 1000
and precision@100:

| Pipeline | recall@100 | recall@1000 | precision@100 | time / query |
|---|---|---|---|---|
| 0p t0, plain K1000 | 0.051 | 0.076 | 0.478 | ~18 ms (GPU) |
| ours, plain K1000 | 0.065 | 0.102 | 0.578 | ~17 ms (GPU) |
| ours, middle K1 10k (swn) | 0.084 | 0.168 | 0.686 | ~41 ms (GPU) |
| ours, middle K1 50k (swn) | 0.096 | 0.215 | 0.744 | ~150 ms (GPU, est.) |
| Foldseek -s 4 | 0.059 | 0.109 | 0.547 | 16 ms (16 CPU threads) |
| Foldseek default | 0.084 | 0.165 | 0.683 | 37 ms |
| Foldseek --max-seqs 10000 | 0.094 | 0.246 | 0.716 | 81 ms |
| Foldseek exhaustive | 0.101 | 0.323 | 0.744 | 2,733 ms |

On SCOPe labels our pipelines lead (superfamily @1000 0.737 vs 0.624 for Foldseek exhaustive); on structure truth
Foldseek's longer lists find more structural neighbours, and at equal precision@100 our middle stage matches Foldseek
default (0.686 vs 0.683). The earlier "Foldseek exhaustive precision 0.063" was an artefact of the naming bug.
The structure truth is still built with 0p's TM and is being deepened (p1g4).

**Is the structure truth biased toward long lists? (coordinator 22:40, item 1; measured 22:40, provisional until the
50k-deep dense run lands).** How the truth pool is built: for each of the 300 queries, (i) the exhaustive 0p run over all
0.5 M AFDB entries (int8 SW on every entry, the SW top 10,000 rescored in 3D) plus the exhaustive SCOPe run, (ii) every
(query, target) pair that any evaluated pipeline returned and that was 0p-aligned (our lists, Foldseek lists with
corrected names). Truth = TM >= 0.5 (shorter chain). The pipelines add only 44.8 of 1,727.7 truth targets per query
(2.6 %): the pool is essentially the dense run and does not favour whoever returns longer lists. Recall against the
dense-only truth and precision with a fixed denominator (hits in the top k / k, so short lists are not rewarded):

| Pipeline | list length | union truth R@1000 | P@100 | P@300 | P@1000 | dense-only R@1000 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|---|---|---|---|
| 0p t0 plain | 1000 | 0.076 | 0.478 | 0.272 | 0.102 | 0.079 | 0.102 | 0.492 |
| ours plain | 1000 | 0.102 | 0.578 | 0.335 | 0.132 | 0.107 | 0.132 | 0.648 |
| ours + middle (10k) | 1000 | 0.168 | 0.686 | 0.464 | 0.219 | 0.176 | 0.219 | 0.737 |
| ours + middle (50k) | 1000 | 0.215 | 0.744 | 0.536 | 0.266 | 0.226 | 0.266 | 0.719 |
| Foldseek -s 4 | 333 | 0.109 | 0.484 | 0.301 | 0.129 | 0.111 | 0.126 | 0.226 |
| Foldseek default | 466 | 0.165 | 0.650 | 0.432 | 0.201 | 0.170 | 0.197 | 0.336 |
| Foldseek max-seqs 10000 | 1942 | 0.246 | 0.698 | 0.506 | 0.295 | 0.251 | 0.288 | 0.495 |
| Foldseek exhaustive | 999 | 0.323 | 0.744 | 0.572 | 0.373 | 0.314 | 0.347 | 0.624 |

The gap is real: at equal list length (P@1000) and against the method-independent dense truth, Foldseek exhaustive leads
(0.347 vs 0.266), and Foldseek with max-seqs 10000 leads our 10k middle stage (0.288 vs 0.219). If anything the dense
truth favours SW-ranked lists like ours (it is the SW top 10,000). At P@100 our 50k middle stage ties Foldseek
exhaustive (0.744). Our lists win on SCOPe labels at every size. Candidate generation is the limit; union candidates
and Foldseek-GPU candidates with our scoring are running (p1u_union05, p8_fsgpu, p1u_union5M).

With the 50k-deep dense truth (p1g4, 22:38; 5,265 truth targets per query, pipelines add 27 = 0.5 %; 296/300 queries
still have TM >= 0.5 targets in the last 500 of the 50k ranks, so the truth is still a lower bound), recall@1000 /
dense-only P@1000: 0p plain 0.032 / 0.102; ours plain 0.042 / 0.132; ours + middle 10k 0.071 / 0.219; ours + middle 50k
0.090 / 0.266; Foldseek -s 4 0.045 / 0.128; default 0.070 / 0.200; max-seqs 10000 0.104 / 0.292; exhaustive 0.132 /
0.360. Precision values do not depend on truth depth beyond the third decimal; the ranking of methods is unchanged.

### Direction 4: two truths side by side (0.5 M, 300 TEST queries)

Structure truth = TM ≥ 0.5 (shorter chain) by 0p alignment, union of: exhaustive 0p over SCOPe40; exhaustive 0p over the
0.5 M subset (all 150 M pairs SW-scored, the SW top 3000 per query 3D-rescored; 876 s on one A40); every pair aligned by an
evaluated pipeline. Mean 947 true targets per query (873 AFDB). Caveat: in 294 of 300 queries TM ≥ 0.5 targets still occur at
SW ranks 2501-3000 (mean 76), so the truth is truncated and favours SW-ranked lists; precision@100 is least affected.
**Provisional:** Foldseek's best AFDB hits (Foldseek TM up to 0.88) are often missing from this truth (outside the SW top
3000), so lists not ranked by 0p SW are under-credited. Being fixed: 0p alignment of Foldseek's lists into the union
truth (p1g2) and a deeper dense truth (SW top 10,000, p1g3). The SCOPe-label columns are final.

| List | SCOPe sf recall @100 / @1000 | structure recall @100 / @1000 | structure precision@100 |
|---|---|---|---|
| Foldseek default | 0.216 / 0.336 | 0.013 / 0.019 | 0.058 |
| 0p t0 Stage 1 | 0.288 / 0.492 | 0.051 / 0.117 | 0.306 |
| 0p t0 K1000 + alignment | 0.378 / 0.492 | 0.082 / 0.117 | 0.478 |
| ours Stage 1 | 0.395 / 0.648 | 0.067 / 0.160 | 0.373 |
| ours K1000 + alignment | 0.447 / 0.648 | 0.106 / 0.160 | 0.578 |
| ours, SW middle K1 10k | 0.413 / 0.715 | 0.137 / 0.251 | 0.684 |
| ours, SW middle K1 50k | 0.369 / 0.692 | 0.157 / 0.314 | 0.739 |
| 0p t0, SW middle K1 50k | 0.390 / 0.688 | 0.147 / 0.278 | 0.706 |
| multi-vector Stage 1 (vs global 0.395 / 0.648, 0.067 / 0.160, 0.374) | 0.376 / 0.613 | 0.064 / 0.158 | 0.365 |
| MLP v1 / v2 Stage 1 | 0.262 / 0.443 ; 0.272 / 0.425 | 0.046 / 0.107 ; 0.052 / 0.117 | 0.284 ; 0.308 |

The truths disagree where expected: the 50k middle stage looks worse than 10k on SCOPe labels and is the best list on
structure truth (the extra entries are AFDB homologs, which SCOPe labels count as misses). Multi-vector and the learned
MLPs (v1, v2) lose on both truths and are dropped. Foldseek exhaustive at 0.5 M is added when its hit list is regenerated.



### Union candidate sources + our middle stage, 0.5 M (measured 22:55; `jobs/p1u_union05.sh`, `make_union_dump.py`)

Budget 10,000 candidates per query, then SW over all -> top 1000 by SW/sqrt(min L) -> 3D. Dense-only 50k-deep structure
truth (no pipeline list contributes), fixed-denominator precision, 300 TEST queries:

| Candidates (10k) | R@1000 | P@100 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|
| ours vector 10k (sum+CSLS) | 0.072 | 0.686 | 0.219 | 0.737 |
| WCCN vector 10k | 0.082 | 0.722 | 0.246 | 0.744 |
| vector 5k + ungapped-diagonal 1k, fill vector | 0.084 | 0.724 | 0.249 | 0.729 |
| vector 9k + Foldseek default hits | 0.092 | 0.752 | 0.270 | 0.725 |
| Foldseek max-seqs-10k hits only (~1,940), our scoring | 0.096 | 0.722 | 0.275 | 0.514 |
| vector 5k + Foldseek max-seqs-10k top 5k | **0.101** | **0.765** | 0.292 | 0.716 |
| ours vector 50k (middle 50k) | 0.091 | 0.744 | 0.266 | 0.719 |
| Foldseek max-seqs 10000 (CPU) | 0.104 | 0.697 | 0.292 | 0.495 |
| Foldseek-GPU max-seqs 10000 | 0.102 | 0.691 | 0.288 | 0.474 |
| Foldseek exhaustive | 0.131 | 0.739 | 0.360 | 0.624 |

Union of our vectors with Foldseek's prefilter candidates, scored by our middle stage, is the best pipeline at the top of
the list (P@100 0.765 vs 0.739 for Foldseek exhaustive) and ties Foldseek max-seqs 10000 at P@1000 while keeping SCOPe
recall (0.716 vs 0.495). Foldseek exhaustive still leads deep in the list (P@1000 0.360). The ungapped-diagonal source
adds little over WCCN vectors. Candidate generation remains the bottleneck at depth.

### Label-free metric on structure truth, 0.5 M (measured 23:40)
Dense-only 50k truth, middle stage over the vector top 10k: wtm swn R@1000 0.081, P@100 0.722, P@1000 0.242 (SCOPe sf
0.744); DEV-WCCN swn 0.082 / 0.722 / 0.246 (0.744). The label-free fit, trained for exactly this target, does not beat
the DEV-fitted one on structure truth; both beat the summed vector (0.072 / 0.686 / 0.219). Decision: keep DEV-WCCN as
the default and ship wtm (`--metric wccn-tm`) as the label-free option whose all-query SCOPe numbers are fully held out.

### The depth gap to Foldseek exhaustive: candidate problem or scoring problem? (measured 01:00-01:40, 0.5 M)

`depth_gap.py`, `depth_gap2.py`, `depth_gap3.py`; truth neighbours (dense 50k truth) in Foldseek exhaustive's top 1000
that our pipelines miss in their top 1000:
- They are mostly domain-in-a-longer-protein matches: median target/query length ratio 3.0-3.2 (shared hits: 1.3-1.7);
  65-71 % of the missed are > 2x longer than the query; TM normalised by the longer chain is < 0.5 for 49-60 %.
- WCCN middle 10k (vector candidates only): 54 % of the missed are beyond vector rank 50k, so for the vector-only
  pipeline it is a candidate problem (a whole-chain vector of a multi-domain protein does not look like the domain).
  The 3Di window vectors of phase 1 (multivec_w120) do not fix it: they hold only 10-14 % of the missed in their top 5000,
  and only 1 % that the WCCN top 50k does not already hold.
- Union pipeline (WCCN 10k + k-mer 10k): 64 % of the missed (67 % of the long ones) ARE among its 20k candidates (Foldseek's
  k-mer prefilter holds 64-74 % of them in its top 20k; the GPU ungapped prefilter 59-77 %). They are lost in selection:
  their SW/sqrt(min L) rank is 1,000-5,000 (median 2,556). 3D-rescoring the top 3,000 instead of 1,000 would put 456
  instead of 276 truth neighbours per query in the rescored pool (5,000: 554).
So with Foldseek's candidates in the union, the remaining gap is mainly scoring (our SW ranks domain-in-long-protein hits
too low before 3D). Experiment queued: 3D on the top 2k / 3k / 5k (p1r3_wide05, p1r3_wide5M).

### 7.5 M two truths (measured 01:26; 14 chunks of exhaustive 0p, ~76,900 truth targets per query)
P@100 / P@1000 / SCOPe sf R@1000: 0p K1000 0.743/0.286/0.287; ours WCCN default 0.879/0.422/0.422; WCCN + middle 10k
0.916/0.594/0.418; two-level 64 B codes + middle 0.916/0.592/0.417 (same as exact); Foldseek default 0.870/0.533/0.143;
max-seqs 10k 0.902/0.673/0.185; max-seqs 100k 0.914/0.723/0.201; exhaustive 0.923/0.746/0.214. Union at 7.5 M running.

### Closing the depth gap at 0.5 M: 3D on more of the middle stage's list (measured 01:45, `jobs/p1r3_wide05.sh`)
Final 3D rescoring on the top N by SW/sqrt(min L) instead of 1000 (final list = top 1000 by final score), dense-only truth:

| Candidates | 3D on | P@100 | P@300 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|---|
| WCCN vector 10k | 1k / 2k / 3k / 5k | 0.722 / 0.723 / 0.723 / 0.723 | 0.508 / 0.515 / 0.517 / 0.518 | 0.246 / 0.277 / 0.284 / 0.287 | 0.744 / 0.764 / 0.765 / 0.765 |
| WCCN 10k + GPU prefilter 10k | 1k / 2k / 3k / 5k | 0.776 / 0.779 / 0.780 / 0.781 | 0.582 / 0.593 / 0.597 / 0.599 | 0.302 / 0.348 / 0.361 / **0.370** | 0.717 / 0.729 / 0.733 / 0.731 |
| WCCN 10k + k-mer 10k | 1k / 2k / 3k / 5k | 0.777 / 0.780 / 0.781 / 0.782 | 0.583 / 0.595 / 0.599 / 0.602 | 0.303 / 0.349 / 0.362 / **0.372** | 0.716 / 0.728 / 0.731 / 0.731 |
| Foldseek exhaustive (reference) | | 0.739 | 0.572 | 0.360 | 0.624 |

With Foldseek's prefilter candidates in the union and 3D on the top 3,000-5,000, our pipeline matches or exceeds Foldseek
exhaustive at every depth on the 0.5 M structure truth (P@1000 0.361-0.372 vs 0.360) and keeps a higher SCOPe recall.
5 M and 7.5 M versions running (p1r3_wide5M, p1r3_wide5M_gp, p1r3_wide75M).

### Wide 3D at 5 M (measured 01:50, `jobs/p1r3_wide5M.sh`; truth: 51,300 TM >= 0.5 neighbours per query)
| Pipeline | P@100 | P@300 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|
| WCCN middle 10k, 3D on 1k / 3k / 5k | 0.901 / 0.902 / 0.902 | 0.798 | 0.538 / 0.592 / 0.594 | 0.473 / 0.469 / 0.469 |
| WCCN 10k + k-mer 10k, 3D on 1k / 3k / 5k | 0.932 / 0.935 / 0.935 | 0.865 / 0.871 / 0.872 | 0.650 / 0.710 / **0.717** | 0.411 / 0.391 / 0.391 |
| WCCN 10k + GPU prefilter 10k, 3D on 1k | 0.931 | 0.862 | 0.647 | 0.412 |
| Foldseek exhaustive | 0.910 | | 0.691 | 0.270 |
| Foldseek max-seqs 10000 | 0.885 | | 0.617 | 0.229 |

At 5 M the union pipeline with 3D on the top 3-5k exceeds Foldseek exhaustive at every depth on structure truth
(P@1000 0.717 vs 0.691, P@100 0.935 vs 0.910) and keeps 1.4x its SCOPe recall. GPU-prefilter version with wide 3D and the
7.5 M versions are running. The label-free metric in the same union (wtm 10k + k-mer 10k): 0.648, same as WCCN (0.650).

### Wide 3D at 7.5 M (measured 02:08, `jobs/p1r3_wide75M.sh`; truth 76,900 neighbours per query)
| Pipeline | P@100 | P@300 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|
| WCCN middle 10k, 3D on 1k / 3k / 5k | 0.916 / 0.917 / 0.917 | 0.829 / 0.833 / 0.833 | 0.594 / 0.645 / 0.648 | 0.418 / 0.410 / 0.411 |
| WCCN 10k + k-mer 10k, 3D on 1k / 3k / 5k | 0.945 / 0.947 / **0.948** | 0.892 / 0.897 / **0.898** | 0.706 / 0.761 / **0.767** | 0.356 / 0.331 / 0.331 |
| WCCN 10k + GPU prefilter 10k, 3D on 1k | 0.943 | | 0.701 | 0.356 |
| Foldseek exhaustive | 0.923 | 0.866 | 0.746 | 0.214 |
| Foldseek max-seqs 100k | 0.914 | 0.855 | 0.723 | 0.201 |
| Foldseek-GPU default / max-seqs 10k (new, x3 = GPU 3) | 0.861 / 0.898 | | 0.524 / 0.662 | 0.135 / 0.183 |

**The depth gap is closed at all three sizes** for the union pipeline with 3D on the top 5k (0.5 M 0.372 vs 0.360, 5 M
0.717 vs 0.691, 7.5 M 0.767 vs 0.746 structure P@1000), with higher P@100 / P@300 and 1.5x the SCOPe recall of Foldseek
exhaustive. Our vectors alone (WCCN middle, 3D on 5k) stay below Foldseek exhaustive deep in the list (0.648 vs 0.746 at
7.5 M) but above Foldseek default, max-seqs 10k and Foldseek-GPU at < 50 ms. Caveat: the 3D budget and the union budget
were chosen on these 300 TEST queries; the disjoint hold-out set B (`jobs/p1_holdB.sh`) checks the 0.5 M result.
SCOPe sf recall drops as more AFDB structural neighbours enter the final 1000 (they count as misses on labels).

### Hold-out B: the depth-gap result on queries that chose nothing (measured 02:25-02:58, `jobs/p1_holdB.sh`, borrowed GPU 2)
The union budget (10k + 10k) and the 3D budget (3k / 5k) were chosen on set A (the 300 phase-1c TEST queries). Set B = 300
further TEST queries disjoint from A (`scale_recall.py --dump-seed 5 --dump-exclude A`); 0.5 M AFDB + SCOPe40; structure
truth from exhaustive 0p runs of B only (dense 0.5 M, top 50,000 rescored; SCOPe all-vs-all); Foldseek lists computed for B.

| Pipeline (set B) | P@100 | P@300 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|
| ours default (WCCN K1000) | 0.640 | 0.382 | 0.142 | 0.718 |
| ours + middle 10k (3D 1k / 5k) | 0.730 / 0.732 | 0.503 / 0.511 | 0.231 / 0.268 | 0.789 / 0.804 |
| ours + GPU prefilter union 20k (3D 1k / 3k / 5k) | 0.793 / 0.797 / **0.798** | 0.579 / 0.595 / **0.598** | 0.296 / 0.351 / **0.359** | 0.761 / 0.765 / 0.765 |
| Foldseek default | 0.674 | 0.445 | 0.198 | 0.323 |
| Foldseek-GPU default | 0.663 | 0.433 | 0.193 | 0.304 |
| Foldseek --max-seqs 10000 | 0.728 | 0.521 | 0.297 | 0.502 |
| Foldseek exhaustive | 0.750 | 0.553 | 0.332 | 0.629 |

Paired bootstrap over queries (2,000 resamples), union + 3D on 5k minus Foldseek exhaustive: +0.048 [+0.035, +0.064] @100,
+0.045 [+0.033, +0.058] @300, +0.028 [+0.017, +0.040] @1000 (3D on 3k: +0.019 [+0.009, +0.031] @1000). Our vectors alone
(middle 10k, 3D on 5k) stay below Foldseek exhaustive deep in the list (-0.064 [-0.079, -0.048] @1000) and tie Foldseek
max-seqs 10000 at the top (+0.004 [-0.015, +0.024] @100). **Gate (held-out confirmation of the depth-gap closure): met.**

### Label-free union with wide 3D at 5 M (measured 03:25, `jobs/p1r3_wide5M_wtm.sh`)
Union of label-free wtm vectors (fitted on AFDB TM >= 0.5 pairs only; no SCOPe label anywhere) 10k + k-mer 10k, 3D on the
top 5k: structure P@100 / P@300 / P@1000 = 0.934 / 0.871 / **0.714**, SCOPe sf R@1000 0.392 (WCCN version 0.935 / 0.872 /
0.717 / 0.391; Foldseek exhaustive 0.910 / - / 0.691 / 0.270). The depth-gap closure does not depend on SCOPe labels.
Engine v8 lists at 5 M (`p8_eng_scale5M`, candidates from the same dumps) reproduce the middle2 numbers (union 3D 3k: 0.705
both; middle 10k: 0.545 vs 0.538 from the in-engine top-N selection by SW/sqrt(min L) vs middle2's).

### Hold-out B, label-free (measured 03:28-03:35, `jobs/p1_holdB_wtm.sh`)
wtm (no SCOPe label anywhere) on the set-B queries: default K1000 0.628 / 0.367 / 0.135 (P@100/300/1000), middle 10k + 3D 5k
0.733 / 0.507 / 0.261, union wtm 10k + GPU prefilter 10k + 3D 5k **0.798 / 0.596 / 0.358** (SCOPe sf 0.770). Minus Foldseek
exhaustive: +0.048 [+0.035, +0.064] @100, +0.043 [+0.031, +0.057] @300, +0.026 [+0.015, +0.038] @1000. The fully held-out
configuration (no labels, no choice made on these queries) beats Foldseek exhaustive at every depth.

### Smaller unions with wide 3D (measured 03:17-03:35, `jobs/p1u_budget3d.sh`; chosen on A, reported on B)
Structure P@100 / P@300 / P@1000 (dense-only truth on A; exhaustive truth on B), 3D on 3k / 5k:

| Union (budget) | set A, 3D 3k | set A, 3D 5k | set B, 3D 5k |
|---|---|---|---|
| WCCN 5k + GPU prefilter 5k (10k) | 0.769 / 0.582 / 0.347 | 0.769 / 0.583 / 0.353 | 0.788 / 0.583 / 0.343 |
| WCCN 10k + GPU prefilter 5k (15k) | 0.775 / 0.589 / 0.352 | 0.776 / 0.591 / 0.360 | 0.794 / 0.590 / 0.349 |
| WCCN 5k + GPU prefilter 10k (15k) | 0.776 / 0.592 / 0.358 | 0.777 / 0.594 / **0.367** | 0.794 / 0.593 / **0.357** |
| WCCN 10k + GPU prefilter 10k (20k) | 0.780 / 0.597 / 0.361 | 0.781 / 0.599 / 0.370 | 0.798 / 0.598 / 0.359 |
| Foldseek exhaustive | | 0.739 / 0.572 / 0.360 | 0.750 / 0.553 / 0.332 |

Choice on A: WCCN 5k + prefilter 10k loses only 0.003 P@1000 against the 20k union with 25 % fewer SW candidates; on B
it is 0.357 vs 0.359 (Foldseek exhaustive 0.332). The prefilter's candidates carry more of the deep-list gain than our
vector's second 5k. Engine time of this variant at 5 M / 7.5 M is being measured (`p8_eng_scale2*`).

### Label-free union with wide 3D at 7.5 M (measured 04:24, `jobs/p1_wtm75M.sh`)
wtm 10k + k-mer 10k, 3D on the top 5k: structure P@100 / P@300 / P@1000 = 0.947 / 0.897 / **0.764**, SCOPe sf 0.329
(Foldseek exhaustive 0.923 / 0.866 / 0.746 / 0.214). With the 5 M (0.714 vs 0.691) and hold-out B (+0.026 [0.015, 0.038])
results: the label-free configuration beats Foldseek exhaustive at every size and depth tested.

### Tool modes measured in the engine at 5 M (`p8_eng_scale2_5M`, v8; lists evaluated on structure truth)
fast K500: 20.6 ms/query engine, P@100 0.833, P@1000 0.232; sensitive K2000 (3D on top 1000 by SW/sqrt(min L)): 36.2 ms,
0.876 / 0.447; union WCCN 5k + GPU prefilter 10k, 3D 5k: 193 ms engine, 0.931 / 0.703 (20k union: 200 ms, 0.933 / 0.710).
At 5 M the smaller union saves only 4 % of engine time (streamed gather and 3D dominate), so the 20k union stays the
deep-list setting.

### Hold-out B with the engine as the tool runs it (measured 04:21-04:25, `jobs/p1_holdB_engine.sh`, v8)
P@100 / P@300 / P@1000 (SCOPe sf R@1000): fast K500 0.598 / 0.326 / 0.104 (0.630); default 0.640 / 0.382 / 0.142 (0.718);
sensitive K2000 0.675 / 0.426 / 0.179 (0.773); middle 10k 0.730 / 0.504 / 0.241 (0.823), 3D on 5k 0.732 / 0.511 / 0.268
(0.804); GPU-prefilter union 20k, 3D on 5k **0.798 / 0.598 / 0.360** (0.765). The in-engine middle stage reproduces the
python middle2 lists (union 0.360 vs 0.359). Foldseek default / exhaustive on B: 0.674 / 0.445 / 0.198 (0.323) and
0.750 / 0.553 / 0.332 (0.629).

### Hold-out B, CPU k-mer union (measured 04:33-04:37, `jobs/p1_holdB_km.sh`)
WCCN 10k + Foldseek k-mer prefilter 10k, 3D on 3k / 5k: P@100 0.798 / 0.799, P@300 0.598 / 0.601, P@1000 0.354 / **0.363**
(SCOPe sf 0.766). Minus Foldseek exhaustive (3D 3k): +0.049 [+0.035, +0.065] @100, +0.045 [+0.033, +0.059] @300, +0.022
[+0.012, +0.033] @1000. Both prefilters (GPU ungapped, CPU k-mer) give the same result on held-out queries.

### 3D on the top 10k (measured 04:37-04:43, `jobs/p1r3_wide10k.sh`)
GPU-prefilter union 20k, 0.5 M. Set A structure P@1000 by 3D budget: 2k 0.348, 3k 0.361, 5k 0.370, 10k 0.376 (P@100 flat
0.779-0.781). Hold-out B: 5k 0.359, 10k 0.365; minus Foldseek exhaustive +0.034 [+0.023, +0.046] @1000. The gain keeps
growing but flattens (+0.006 for doubling 5k -> 10k, at roughly +30 ms/query of 3D at 0.5 M); 5k stays the default deep setting.

### Hold-out B CIs under protocol C4 (04:58)
`holdB_eval.py` now runs 10,000 replicates and resamples query clusters (SCOPe fold of the query, 156 folds); the per-query
bootstrap is kept. Minus Foldseek exhaustive @1000, cluster CI: GPU union 3D 5k +0.028 [+0.013, +0.046]; engine run of the
same +0.029 [+0.014, +0.047]; k-mer union 3D 5k +0.031 [+0.016, +0.050]; label-free union 3D 5k +0.026 [+0.011, +0.044];
GPU union 3D 10k +0.034 [+0.019, +0.051]; GPU union 3D 3k +0.019 [+0.005, +0.036]. @100: GPU union 3D 5k +0.048
[+0.033, +0.067]. Every union setting stays above zero with fold clustering; the CIs widen by about a third.

### Significance at 5 M / 7.5 M (set A, 300 queries, 10,000-replicate fold-cluster bootstrap, 152 folds; 05:05)
Union + 3D on 5k minus Foldseek exhaustive, structure precision:

| | @100 5 M | @100 7.5 M | @1000 5 M | @1000 7.5 M |
|---|---|---|---|---|
| k-mer union | +0.025 [+0.009, +0.045] | +0.025 [+0.009, +0.043] | +0.025 [+0.004, +0.048] | +0.020 [+0.001, +0.042] |
| GPU-prefilter union | +0.023 [+0.007, +0.041] | +0.022 [+0.007, +0.040] | +0.019 [-0.002, +0.042] | +0.013 [-0.007, +0.034] |
| label-free (wtm) k-mer union | +0.024 [+0.008, +0.044] | +0.024 [+0.008, +0.043] | +0.023 [+0.002, +0.046] | +0.018 [-0.002, +0.040] |

**Honest reading:** at scale every union variant is significantly better at @100. At @1000 the k-mer union is
significantly better at both sizes (lower bounds just above zero); the GPU-prefilter union and the label-free union at
7.5 M are ahead on the point estimate but their fold-cluster CIs include zero, so for them the claim at @1000 and scale is
"at least equal to Foldseek exhaustive, at 1/27-1/31 of its time", not "better". (Set A also chose the budgets; hold-out B
at 0.5 M is significant for all variants.)

### Tool modes at 7.5 M (structure truth; 05:10)
fast K500 P@100 0.860 / P@1000 0.260 (22 ms engine); sensitive K2000 0.895 / 0.505 (38 ms); WCCN 5k + GPU prefilter 10k,
3D 5k 0.944 / 0.752 (186 ms engine) vs 20k union 0.945 / 0.759 (218 ms). Foldseek-GPU default 0.861 / 0.524 at 98 ms:
our sensitive mode beats it at 38 ms (+ scan).

### 3D on 10k at 5 M (`jobs/p1r3_wide5M_10k.sh`, 04:44-05:06)
GPU-prefilter union 20k, 3D on the top 10k: P@100 0.933, P@1000 0.713 (3D 5k: 0.933 / 0.710), SCOPe sf 0.393. Minus
Foldseek exhaustive @1000 +0.022 [+0.000, +0.044] (fold-cluster bootstrap): doubling the 3D budget adds +0.003 at 5 M
(+0.006 at 0.5 M) and brings the GPU-prefilter union to the edge of significance. Not worth the extra 3D time as default.

### CORRECTION (06:40): the 5 M / 7.5 M / hold-out-B Foldseek exhaustive baselines used `-e 10`
An independent verifier (see `research/master/verify/README.md`) found that the Foldseek exhaustive runs at 5 M, 7.5 M and on
hold-out B used `-e 10` instead of the protocol's `-e inf` (set A at 0.5 M is correct). With `-e 10` some queries get short
lists, which lowers Foldseek's P@1000. On the 278 of 300 queries with complete lists at 7.5 M the gain at P@100 is
+0.003..+0.005 (n.s.) and at P@1000 negative (GPU union -0.014 [-0.025, -0.004]). **The scale and hold-out-B claims above are
suspended until the `-e inf` rerun (`jobs/p8_fs_exh_einf.sh`) is evaluated.** The 0.5 M set-A result stands, and on an
independent TM-align truth it is stronger (P@1000 +0.043 by shorter chain).

### Own candidate source (removing the Foldseek-prefilter dependency): first attempt, NEGATIVE, stopped (06:45-07:05)
Coordinator item (1). Prototype, no Foldseek code or alphabet: residue states from spherical k-means of 0p's per-residue
feature directions (fitted on 2 M unlabelled AFDB residues; `ownpref/kmeans_states.py`), then either a spaced k-mer index
with two-hit diagonals and an ungapped extension (`cpp/zp_kpref.cpp`, 45-65 ms/query CPU at 0.5 M) or an exhaustive ungapped
best-diagonal scan (`cpp/zp_ungapped.cpp`, CPU reference, 1.4-3.6 s/query). Coverage of the 0.5 M structure truth by the top
10,000 AFDB candidates (50 or 300 set-A queries; `ownpref/cov_eval.py`), and the share of the truth outside the WCCN top 10k
that the source adds ("complement"):

| Source | R@10k | complement |
|---|---|---|
| WCCN vectors | 0.094 | - |
| Foldseek-GPU ungapped prefilter | 0.170 | 0.127 |
| Foldseek k-mer prefilter | 0.165 | 0.121 |
| own k-mer, 20 raw states (best variant) | 0.064 | 0.046 |
| own exhaustive ungapped, 20 / 256 raw states | 0.051 / 0.053 | 0.025 / 0.024 |
| own, 20 centred states (k-mer / ungapped) | 0.046 / 0.039 | 0.023 / 0.012 |

Even an exhaustive ungapped scan with 256 states reaches a third of Foldseek's coverage, so the loss is in the alphabet, not
in the k-mer heuristics: unsupervised clusters of 0p's features (which share a large common direction, |mean| 0.79) do not
carry the local-structure signal that Foldseek's learned 3Di alphabet does. A fix would need a substitution-trained alphabet
(states and log-odds learned from aligned homologous residue pairs). Not pursued: the owner stopped new experiment families
at 07:05. **Conclusion: the union result depends on Foldseek's prefilter; this is stated as a limit.**

### Hold-out B against Foldseek exhaustive with -e inf (07:10, `fs_fixed/fs_exhinf_B.tsv` from `p8_fs_exh_einf`)
Foldseek exhaustive -e inf on B: P@100 / P@300 / P@1000 0.765 / 0.574 / 0.362 (sf 0.651); with -e 10 it was 0.750 / 0.553
/ 0.332. Our GPU union 3D 5k minus it (fold-cluster CI): @100 +0.033 [+0.021, +0.045], @300 +0.024 [+0.013, +0.035],
@1000 -0.002 [-0.012, +0.008]. k-mer union +0.034 / +0.027 / +0.001; label-free +0.032 / +0.022 / -0.004; one engine call
+0.033 / +0.024 / -0.001. **Final hold-out reading: better at the top of the list, equal at depth 1000.** The earlier
"+0.028 @1000" on B was an artefact of the -e 10 baseline.
