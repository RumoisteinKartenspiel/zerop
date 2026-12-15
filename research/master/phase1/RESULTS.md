# Phase 1: does the shortlist survive scale? (status: DRAFT 19:20, 7.5 M / clusters / contamination pending)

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
| sum0.5 | 1280 | 2,011,202 | 0.753/0.434/0.152 | 0.839/0.599/0.327 |
| sum0.5 | 1280 | 5,011,202 | 0.689/0.341/0.093 | 0.795/0.507/0.223 |
| sum0.5+csls | 1280 | 11,202 | 0.971/0.884/0.771 | 0.997/0.988/0.981 |
| sum0.5+csls | 1280 | 511,202 | 0.873/0.641/0.355 | 0.935/0.796/0.598 |
| sum0.5+csls | 1280 | 2,011,202 | 0.815/0.517/0.211 | 0.889/0.683/0.420 |
| sum0.5+csls | 1280 | 5,011,202 | 0.758/0.415/0.125 | 0.853/0.593/0.300 |
| sum0.5-itq512a | 64 | 11,202 | 0.943/0.815/0.671 | 0.996/0.982/0.976 |
| sum0.5-itq512a | 64 | 511,202 | 0.765/0.488/0.263 | 0.863/0.671/0.472 |
| sum0.5-itq512a | 64 | 2,011,202 | 0.675/0.360/0.142 | 0.783/0.523/0.304 |
| sum0.5-itq512a | 64 | 5,011,202 | 0.601/0.280/0.086 | 0.728/0.434/0.210 |
| sum0.5-itq512a+csls | 64 | 11,202 | 0.970/0.886/0.781 | 0.997/0.987/0.983 |
| sum0.5-itq512a+csls | 64 | 511,202 | 0.852/0.609/0.347 | 0.923/0.775/0.578 |
| sum0.5-itq512a+csls | 64 | 2,011,202 | 0.779/0.473/0.201 | 0.869/0.649/0.408 |
| sum0.5-itq512a+csls | 64 | 5,011,202 | 0.713/0.372/0.117 | 0.824/0.552/0.289 |
| sum0.5-pca128i8+csls | 128 | 11,202 | 0.965/0.874/0.760 | 0.996/0.987/0.978 |
| sum0.5-pca128i8+csls | 128 | 511,202 | 0.859/0.636/0.385 | 0.931/0.803/0.629 |
| sum0.5-pca128i8+csls | 128 | 2,011,202 | 0.794/0.509/0.241 | 0.879/0.684/0.452 |
| sum0.5-pca128i8+csls | 128 | 5,011,202 | 0.730/0.409/0.152 | 0.837/0.592/0.336 |
| sum0.5-pq128+csls | 128 | 11,202 | 0.965/0.872/0.750 | 0.996/0.987/0.978 |
| sum0.5-pq128+csls | 128 | 511,202 | 0.858/0.613/0.348 | 0.926/0.781/0.589 |
| sum0.5-pq128+csls | 128 | 2,011,202 | 0.787/0.480/0.195 | 0.874/0.657/0.408 |
| sum0.5-pq128+csls | 128 | 5,011,202 | 0.722/0.379/0.118 | 0.831/0.561/0.281 |
| t0 | 1024 | 11,202 | 0.924/0.773/0.583 | 0.990/0.966/0.916 |
| t0 | 1024 | 511,202 | 0.781/0.487/0.238 | 0.864/0.654/0.427 |
| t0 | 1024 | 2,011,202 | 0.711/0.375/0.131 | 0.797/0.520/0.280 |
| t0 | 1024 | 5,011,202 | 0.653/0.302/0.079 | 0.752/0.440/0.192 |
| t0 | 1024 | 7,514,970 | 0.624/0.270/0.062 | 0.731/0.405/0.159 |
| t0+csls | 1024 | 11,202 | 0.947/0.808/0.666 | 0.994/0.975/0.946 |
| t0+csls | 1024 | 511,202 | 0.831/0.559/0.299 | 0.903/0.722/0.520 |
| t0+csls | 1024 | 2,011,202 | 0.776/0.451/0.181 | 0.851/0.600/0.358 |
| t0+csls | 1024 | 5,011,202 | 0.724/0.369/0.116 | 0.811/0.516/0.256 |
<!--/TABLE_1B-->

r_t from a sample: CSLS uses the mean of the 5 largest similarities to a fixed random 20,000-entry reference sample
(0.4 % of 5 M). On plain SCOPe it equals the full k = 50 version (0.971/0.884/0.771 vs 0.971/0.886/0.763), and at
5 M it still adds +0.07 superfamily recall @1000: the sampled r_t works.

## Extrapolation to 54 M (recall linear in log10 N, fit over 0.5-5/7.5 M)

<!--TABLE_EXTRAP-->
| method | budget | level | N (M): recall | slope per x10 | @54 M |
|---|---|---|---|---|---|
| sum0.5+csls | 1000 | family | 0.5: 0.873, 2.0: 0.815, 5.0: 0.758 | -0.115 | 0.644 |
| sum0.5+csls | 1000 | superfamily | 0.5: 0.641, 2.0: 0.517, 5.0: 0.415 | -0.227 | 0.185 |
| sum0.5+csls | 1000 | fold | 0.5: 0.355, 2.0: 0.211, 5.0: 0.125 | -0.232 | 0.000 |
| sum0.5+csls | 5000 | family | 0.5: 0.935, 2.0: 0.889, 5.0: 0.853 | -0.083 | 0.769 |
| sum0.5+csls | 5000 | superfamily | 0.5: 0.796, 2.0: 0.683, 5.0: 0.593 | -0.203 | 0.387 |
| sum0.5+csls | 5000 | fold | 0.5: 0.598, 2.0: 0.420, 5.0: 0.300 | -0.301 | 0.000 |
| sum0.5-itq512a+csls | 1000 | family | 0.5: 0.852, 2.0: 0.779, 5.0: 0.713 | -0.139 | 0.574 |
| sum0.5-itq512a+csls | 1000 | superfamily | 0.5: 0.609, 2.0: 0.473, 5.0: 0.372 | -0.237 | 0.130 |
| sum0.5-itq512a+csls | 1000 | fold | 0.5: 0.347, 2.0: 0.201, 5.0: 0.117 | -0.232 | 0.000 |
| sum0.5-itq512a+csls | 5000 | family | 0.5: 0.923, 2.0: 0.869, 5.0: 0.824 | -0.099 | 0.724 |
| sum0.5-itq512a+csls | 5000 | superfamily | 0.5: 0.775, 2.0: 0.649, 5.0: 0.552 | -0.224 | 0.324 |
| sum0.5-itq512a+csls | 5000 | fold | 0.5: 0.578, 2.0: 0.408, 5.0: 0.289 | -0.291 | 0.000 |
| sum0.5-pca128i8+csls | 1000 | family | 0.5: 0.859, 2.0: 0.794, 5.0: 0.730 | -0.129 | 0.602 |
| sum0.5-pca128i8+csls | 1000 | superfamily | 0.5: 0.636, 2.0: 0.509, 5.0: 0.409 | -0.228 | 0.177 |
| sum0.5-pca128i8+csls | 1000 | fold | 0.5: 0.385, 2.0: 0.241, 5.0: 0.152 | -0.236 | 0.000 |
| sum0.5-pca128i8+csls | 5000 | family | 0.5: 0.931, 2.0: 0.879, 5.0: 0.837 | -0.095 | 0.741 |
| sum0.5-pca128i8+csls | 5000 | superfamily | 0.5: 0.803, 2.0: 0.684, 5.0: 0.592 | -0.212 | 0.375 |
| sum0.5-pca128i8+csls | 5000 | fold | 0.5: 0.629, 2.0: 0.452, 5.0: 0.336 | -0.295 | 0.031 |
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
| t0@500000 family | | 9.3% | 0.594 / 0.740 / 0.839 | 0.630 / 0.744 / 0.839 |
| t0@500000 superfamily | | 9.3% | 0.288 / 0.492 / 0.644 | 0.325 / 0.498 / 0.644 |
| t0@500000 fold | | 9.3% | 0.043 / 0.194 / 0.371 | 0.054 / 0.202 / 0.371 |
<!--/TABLE_1C-->

## Fallbacks

- **Two-level index** (plan's fallback): coarse 64 B ITQ-512 sign codes (or 128 B PCA int8) + r_t over all entries,
  top 0.1 % (≥ 5,000) reranked with the full summed vector. Its recall is bounded by the full vector's, so it
  solves the bytes/entry condition, not the recall drop. Measured: <!--TABLE_2LVL-->
pending
<!--/TABLE_2LVL-->
- **Several vectors per protein** (per segment / 100-residue window, max-sim): aimed at multi-domain *targets*.
  In this benchmark the queries and the labelled positives are single SCOPe domains, so windows cannot raise
  the score of a labelled positive; they can only add high-scoring windows of AFDB proteins. Those windows are
  mostly real domain homologs (a SCOPe domain's relatives inside multi-domain AFDB proteins), i.e. exactly the
  "contamination" of 1c, which counts as a miss here. Multi-vector therefore cannot help the gate metric by
  construction, while it can help the real use case (finding domain homologs inside long AFDB entries). It is
  deferred until an AFDB-homolog recall metric exists (1c labels), not tested here.

## Gate decision

GATE
