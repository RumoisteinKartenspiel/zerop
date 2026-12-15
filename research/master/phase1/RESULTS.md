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
| Foldseek default, 7.5 M | 0.205 / 0.326 / 0.408 | 0.056 / 0.088 / 0.143 | 0.000 / 0.001 / 0.002 | 364 ms |
| 0p (t0 K1000 + 0p), 7.5 M | 0.431 / 0.543 / 0.587 | 0.165 / 0.227 / 0.287 | 0.006 / 0.022 / 0.046 | |
| ours (K1000 + 0p), 7.5 M | 0.447 / 0.615 / 0.702 | 0.174 / 0.287 / 0.393 | 0.011 / 0.025 / 0.073 | |

Engine times at 0.5 M and Foldseek with larger budgets at 7.5 M (--max-seqs 1000, exhaustive) are queued
(p8_scale_engine, p8_fs_scale_big). With SCOPe labels every AFDB homolog counts as a miss; the structure-truth
column (TM ≥ 0.5 by exhaustive 0p alignment over the 0.5 M subset) is added below when p1g finishes.

Direction 2 (learned Stage-1 map, AFDB-only TM labels; `phase1/traindata.py`, `phase1/train_mlp.py`): v1 (PCA
start) and v2 (residual, identity start) both fit the AFDB pairs (held-out contrastive loss 2.2 vs 5.5 for the
summed vector) but lose SCOPe-label recall (plain SCOPe TEST @1000, superfamily: v1 0.547, v2 0.590 vs 0.886;
0.5 M: v1 0.482, v2 0.418 vs 0.641; v1 at 5 M: 0.333 vs 0.415, fold +0.043). v3 (epoch chosen on DEV labels)
queued. <!--DIR2-->

