# stage1: how small and how fast can the Stage-1 prefilter be?

Everything below is on the 2,000-query subset searched against all 11,211 SCOPe40 targets. "e2e" means
stock Stage 2 + Stage 3 (rescore3d) run on the candidate list, and ROC5 is fam / sf / fold. B/res is given
at L=174 (SCOPe40 mean length) and L=268 (AFDB mean length).

## Method: exact end-to-end evaluation of any candidate list (allpairs.py)
Stage 2/3 scores of a (query, target) pair do not depend on the other candidates (csls=0, per-sequence
comp-bias). So I ran the stock engine once with `--cands-tsv` holding all 2000 x 11210 pairs and
`--max-out 11211` (1282 s, 4 threads), and stored the 2000 x 11211 final score matrix
(cache/allpairs_r3d1.npy). The e2e score of a candidate list is then: restrict each query's hits to its
candidates, keep the top 1000 by final score (the engine's --max-out), and evaluate with
harness.evaluate_hits.
**Validated:** the table gives exactly the numbers of a real engine run, both with the stock top-1000 as
`--cands-tsv` (0.899/0.640/0.215 ; 0.151/0.412/0.476) and with the engine's own `--topk 500/300/100/50`
runs (identical to 3 decimals).
Ground truths: (i) stock fp16 cosine top-1000 (`rec1000`); (iii) `rel` = targets in the same fold that
rank above the 5th other-fold hit in the final ranking with **no prefilter** (the hits that matter;
43.7 per query). The stock top-1000 contains only 0.885 of them. (ii), the same set taken from the stock
final list, is a subset of the stock top-1000 by construction, so I used (iii) instead.

## 1. Accuracy vs shortlist size (stock 512-D cosine)
| shortlist | ROC5 fam/sf/fold | sens@FDR1/5/10 | rel recall | engine time (4 thr, shared box) |
|---|---|---|---|---|
| none (all 11,210) | **0.932/0.703/0.244** | 0.150/0.424/0.495 | 1 | 1282 s |
| 5000 | 0.931/0.698/0.243 | 0.150/0.424/0.495 | | |
| 3000 | 0.926/0.686/0.239 | 0.150/0.422/0.492 | | |
| 2000 | 0.920/0.672/0.231 | 0.150/0.420/0.488 | | |
| 1000 (stock) | 0.899/0.640/0.215 | 0.151/0.412/0.476 | 0.885 | 152 s |
| 500 | 0.874/0.594/0.198 | 0.157/0.396/0.452 | 0.814 | 69 s |
| 300 | 0.852/0.557/0.181 | 0.156/0.377/0.427 | 0.756 | 74 s* |
| 100 | 0.789/0.455/0.132 | 0.162/0.319/0.351 | 0.618 | 49 s* |
| 50 | 0.737/0.386/0.101 | 0.161/0.269/0.288 | 0.529 | 30 s |
(*the timings are noisy because the machine is shared; Stage 2+3 cost is roughly linear in the shortlist size.)
**The stock Stage 1 already costs 0.033/0.063/0.029 ROC5 at top-1000.** On SCOPe40, top-1000 is 9 % of
the database. At 54M entries, 1000 is 0.002 %, so Stage-1 ranking quality, not its size, is the dominant
risk at AFDB scale.

## 2-5. Prefilter table (e2e at shortlist 1000 and 300; codebooks fitted on a random half of the domains)
| method | disk B/entry | B/res L=174 / 268 | rec1000 | rel@1000 | e2e K=1000 ROC5 | sens@FDR1/5/10 | e2e K=300 ROC5 |
|---|---|---|---|---|---|---|---|
| stock fp16 512-D | 1024 | 5.89 / 3.82 | 1.000 | 0.885 | 0.899/0.640/0.215 | 0.151/0.411/0.476 | 0.852/0.557/0.181 |
| SQ8 | 512 | 2.94 / 1.91 | 0.997 | 0.885 | 0.899/0.640/0.215 | .151/.411/.476 | 0.852/0.557/0.181 |
| SQ4 (clip 4 sd) | 256 | 1.47 / 0.96 | 0.946 | 0.884 | 0.899/0.638/0.215 | .150/.411/.476 | 0.849/0.556/0.180 |
| SQ2 | 128 | 0.74 / 0.48 | 0.864 | 0.874 | 0.895/0.629/0.209 | | 0.836/0.539/0.172 |
| PQ128x8 | 128 | 0.74 / 0.48 | 0.907 | 0.874 | 0.895/0.632/0.211 | | 0.840/0.538/0.175 |
| OPQ128x8 | 128 | 0.74 / 0.48 | 0.963 | 0.882 | 0.897/0.637/0.214 | | 0.847/0.554/0.181 |
| PCA256-SQ8 | 256 | 1.47 / 0.96 | 0.508 | 0.876 | 0.894/0.624/0.223 | | 0.824/0.514/0.190 |
| **ITQ 511 bits** | **64** | 0.37 / 0.24 | 0.599 | **0.894** | **0.901/0.639/0.225** | .148/.406/.470 | 0.848/0.554/0.197 |
| OPQ64x8 | 64 | 0.37 / 0.24 | 0.927 | 0.875 | 0.892/0.631/0.213 | | 0.836/0.546/0.175 |
| PQ64x8 | 64 | | 0.828 | 0.854 | 0.884/0.616/0.205 | | |
| SQ1 (sign around mean) | 64 | | 0.759 | 0.818 | 0.870/0.597/0.194 | | |
| PCA128-SQ4 | 64 | | 0.490 | 0.860 | 0.886/0.609/0.220 | | |
| **ITQ 256 bits** | **32** | 0.18 / 0.12 | 0.587 | 0.886 | 0.897/0.629/0.223 | .149/.404/.466 | 0.843/0.539/0.193 |
| OPQ32x8 | 32 | | 0.852 | 0.860 | 0.885/0.619/0.207 | | 0.817/0.519/0.169 |
| OPQ64x4 (fast-scan) | 32 | | 0.844 | 0.856 | 0.886/0.619/0.206 | | |
| RQ32x8 | 32 | | 0.871 | 0.863 | 0.885/0.624/0.214 | | |
| PCA64-SQ4 | 32 | | 0.480 | 0.841 | 0.872/0.593/0.217 | | |
| ITQ 128 bits | 16 | 0.09 / 0.06 | 0.578 | 0.874 | 0.888/0.622/0.223 | | 0.820/0.522/0.191 |
| **ITQ-tier0 64 b + ITQ-codehist 64 b** | **8 disk (+8 RAM from codes)** | 0.05 / 0.03 | 0.538 | 0.899 | **0.902/0.640/0.232** | .150/.408/.471 | 0.835/0.547/0.215 |
| OPQ16x8 | 16 | | 0.773 | 0.839 | 0.871/0.603/0.201 | | |
| ITQ 64 bits | 8 | | 0.566 | 0.858 | 0.880/0.606/0.225 | | 0.799/0.499/0.197 |
| *zero storage (from a K=256 residue code string)* | | | | | | | |
| pool.py on centroid-decoded descriptors | 0 | 0 | 0.720 | 0.840 | 0.873/0.604/0.204 | | 0.798/0.500/0.163 |
| raw bag-of-codes (256-D) | 0 | 0 | 0.533 | 0.862 | 0.886/0.626/0.212 | | |
| centred sqrt bag-of-codes (256-D) | 0 | 0 | 0.457 | 0.885 | 0.898/0.638/0.228 | | 0.823/0.527/0.195 |
| uni+bi(lag1)+bi(lag2), sqrt, uncentred | 0 | 0 | 0.534 | 0.891 | 0.905/0.645/0.218 | | 0.850/0.553/0.195 |
| **centred k-mer mix 0.5·uni + lag1 + lag2** | **0** | **0** | 0.451 | **0.930** | **0.918/0.668/0.238** | .150/.418/.485 | **0.878/0.590/0.224** |
| centred mix 1·uni + lag1 + lag2 + lag3 | 0 | 0 | 0.457 | 0.926 | 0.916/0.665/0.237 | .150/.417/.484 | 0.873/0.589/0.219 |
| same, randomly projected + PCA256, float | 0 (1 KB RAM) | 0 | 0.458 | 0.907 | 0.909/0.654/0.234 | | 0.848/0.560/0.208 |
| same, ITQ 511 / 256 / 128 bits (RAM) | 0 | 0 | 0.43 | 0.885 / 0.884 / 0.878 | 0.897/0.634/0.232 ; 0.899/0.632/0.225 ; 0.886/0.629/0.229 | | |
| *fusion* tier0 fp16 cos + 1·mix | 1024 | 5.89 / 3.82 | 0.749 | 0.936 | 0.920/0.669/0.232 | .150/.421/.487 | **0.889/0.615/0.217** |
| tier0 fp16 cos + 2·mix | 1024 | | 0.651 | 0.940 | **0.922/0.674/0.235** | .150/.420/.488 | 0.889/0.613/0.221 |

Notes on how these numbers were made:
- s2_codecs.py does the codec sweep (vq.py holds the codecs; asymmetric float query against the decoded
  entry, which is mathematically ADC for PQ). analyze.py computes rec / rel / e2e.
- s4_codes.py: spherical k-means with K=256 on 55-D descriptors from residues of a random half of the
  domains (mean cos(descriptor, centroid) = 0.856). s4b_hist.py: centred-cosine k-mer blocks. Each block
  is the sqrt of the normalised count vector of unigrams, or of (c_j, c_{j+lag}) pairs within one segment
  (65,536 bins); the mean is subtracted (fitted on a half of the domains); the scores are cosines per
  block, combined with weights. The weights were picked from 6 tries on the subset, so the best weight
  is mildly optimistic; all the mixes with lag 1 and lag 2 are within 0.01 of each other.
- Generalisation of the codebook: rel@1000 of the k-mer mix is 0.929 on queries whose domains were in the
  k-means half and 0.931 on held-out domains, so the codebook does not overfit.
- Recall of the stock top-1000 (`rec1000`) is a poor proxy. ITQ and the code histograms keep only 45-60 %
  of the stock list yet match or beat it end-to-end: below the true hits, the stock ranking is mostly
  noise.

## 3. Two-step schemes
Not run (dropped for time; s3_twostep.py is written but was not executed). What the data say instead:
re-ranking a small-code pool with the exact fp16 cosine can at best reproduce the stock list, which is
itself 0.885 rel and 0.640 sf. A larger shortlist helps far more than a better approximation of the
cosine: stock top-2000 gives 0.920/0.672/0.231. ITQ-256 (32 B) already matches fp16 at K=1000, so a
second, re-ranking step with a bigger code buys nothing measurable.

## 5. Is the 512-D vector the best prefilter? (s5_learned.py, half-B superfamily queries, n=999)
| projection of tier0 | sf-recall@100/300/1000 | rel@300/1000 |
|---|---|---|
| stock cosine | 0.613/0.727/0.851 | 0.758/0.887 |
| PCA whitening (power 0.25 / 0.5 / 1) | ≤ stock (whitening hurts at 0.5 and 1) | 0.751 / 0.710 / 0.530 at 1000 |
| supervised LDA (within-sf whitening λ=1·mean eig, top-128 directions; fitted on half-A superfamilies) | 0.630/0.751/0.869 | 0.783/0.907 |
A label-fitted linear map gains about 0.02 in recall. The unsupervised, zero-storage code k-mer mix
gains 0.045 in rel@1000 (0.930 vs 0.885), so **the 512-D pooled vector is not the best prefilter**. Local
k-mer composition of a residue alphabet ranks homologs better, and it adds to tier0 (fusion 0.940).

## Scan cost (bench/scanbench.c, synthetic 1M entries, Zen3 5955WX, shared box, measured)
| scan | B/entry | 1 core ms/query/1M | 4 cores ms/query/1M | extrapolated 54M, 1 core | 54M, 16 cores (est.) |
|---|---|---|---|---|---|
| fp16 x512 FMA (stock) | 1024 | 64 | 35 | 3.5 s | about 0.4 s for one query (bandwidth, 55 GB/pass); batching 64 queries makes it compute-bound at about 0.6 core-s/query |
| int8 x64 | 64 | 6.3 | 2.5 | 0.34 s | about 0.03 s |
| PQ32x8 ADC float LUT | 32 | 17 | 11 | 0.93 s | about 0.06 s |
| PQ64x4 / 4-bit LUT fast-scan (= asymmetric ITQ-256 with nibble LUTs) | 32 | 2.1 | 0.95 | 0.11 s | under 0.01 s compute; bandwidth-bound at 1.7 GB/pass |
| PQ128x4 fast-scan (= asym ITQ-512) | 64 | 4.3 | 1.4 | 0.23 s | about 0.02 s |
| Hamming 256 bits (symmetric) | 32 | 3.2 | 0.83 | 0.17 s | |
| asymmetric bits via byte LUT (naive) | 32 | 18 | 4.3 | 0.97 s | |
| residue-code unigram LUT stream (zero storage) | about 268 (the code string) | 113 | 26 | 6.1 s | about 0.5 s |
| residue-code bigram LUT stream (256 KB table) | about 268 | 192 | 45 | 10.4 s | about 0.8 s |
Caveat: 1M x 8-64 B fits in L3 (64 MB), so the small-code numbers are optimistic. At 54M they are
bound by DRAM bandwidth, which is still under 0.05 s/query on 16 cores at 32 B/entry. The 54M
numbers are linear extrapolations, not measurements.
**Zero-storage streaming cost:** the k-mer mix needs about 3 table lookups per residue (unigram plus two
pair tables), i.e. about 0.5 s/query/1M on one core. At 54M x 268 residues that is about 27 core-seconds
per query (about 2 s on 16 cores), compute-bound and not amortised by query batching. That is 10-50x
the cost of a 32-B code scan and comparable to or worse than the stock fp16 scan. The streamed
(linear) form also cannot apply the per-entry sqrt exactly. For the pair blocks this hardly matters,
since nearly every pair count is 0 or 1, but the streamed form was **not measured**. If the per-entry
k-mer vectors are instead built into RAM when the DB loads, every compression I tried (random
projection plus PCA, ITQ) lost most of the gain (rel 0.885-0.907).

## Best design per budget (e2e K=1000, ROC5 fam/sf/fold; stock 0.899/0.640/0.215)
- **about 64 B/entry (0.24 B/res at L=268):** ITQ 511 bits of tier0 gives 0.901/0.639/0.225, equal to stock
  within noise at 1/16 of the size. Scan with 4-bit LUT fast-scan: about 0.23 s/query/core at 54M.
- **about 32 B (0.12 B/res):** ITQ 256 bits gives 0.897/0.629/0.223 (−0.011 sf, borderline). OPQ, PQ and RQ
  at 32 B are clearly worse (0.885/0.62/0.21).
- **about 16 B (0.06 B/res):** ITQ 64 bits of tier0 on disk (8 B), plus ITQ 64 bits of the code-histogram
  mix built from the residue codes at load time (8 B RAM, 0 disk), gives 0.902/0.640/0.232, equal to stock.
  ITQ-128 of tier0 alone gives 0.888/0.622/0.223.
- **0 B:** the centred code k-mer mix (K=256 alphabet; uni + lag-1 + lag-2 pairs) gives
  **0.918/0.668/0.238. It beats stock by +0.019/+0.028/+0.023.** At shortlist 300 it gives 0.878/0.590/0.224
  vs the stock 0.852/0.557/0.181 at 300. So yes, a prefilter beats the stock 512-D cosine at a fixed
  shortlist size, and it needs no stored bytes. The catch is the scan cost of about 27 core-s/query at
  54M, unless a compact RAM form can be found that keeps the gain (not found yet).
- Best accuracy overall: stock fp16 cosine fused with the k-mer mix, 0.922/0.674/0.235 (K=1000) and
  0.889/0.615/0.217 (K=300).

## What breaks at 54M entries
- A top-1000 shortlist is 0.002 % of AFDB. The 9 % used on SCOPe40 overstates every recall number here,
  and the gaps between prefilters will widen. Stage-1 ranking quality matters more than its size.
- Zero-storage streaming over the residue codes touches 14.5 G residues per query. It is not cacheable
  in a small RAM form without loss (so far).
- The all-pairs exact evaluation trick is a SCOPe40-only tool.
- Codebooks (ITQ, k-means, the centring mean) were fitted on about 5.6k domains. At scale they should be
  refitted on a DB sample; that is unsupervised and cheap.

## Skipped or not done
Step 3 two-step runs; K other than 256; e2e for the supervised LDA (recall only); fusing ITQ-511 of
tier0 with the full k-mer mix; a C implementation of the streamed k-mer scorer; codec runs with
codebooks fitted on all domains; any run on all 11,211 queries.

## Addendum: CSLS on the best Stage-1 candidates (s7_csls.py, log s7_csls.log, results_s7_csls.json)
Ranking is sim − 0.5·r_t. r_t is the mean similarity of target t to its 200 nearest DB entries (self
excluded), computed in the same representation; for ITQ, t's own float projection is the query side.
e2e comes from the all-pairs table (no engine re-runs). "sub" is all 2,000 subset queries; "B" is the
accuracy agent's held-out half (exp/accuracy/q_sub_B.txt, 1,026 queries, superfamily split). The
histogram-mix weights were picked on the whole subset; the CSLS parameters (0.5, k=200) were tuned by the
accuracy agent on half A. Fusion terms are scaled by the std of each similarity over the subset queries
(no labels). Disk bytes: r_t is one more per-entry scalar (+2 B as fp16), computed at build time.
"mix" is the 0-byte centred code k-mer mix; ITQ-511+mix uses mix weights (0.5, 1, 1) and fusion
"z1" (equal weight after std scaling).

ROC5 fam/sf/fold (sens@FDR are in the log):
| Stage 1 | disk B/entry | K=300 sub | K=300 B | K=1000 sub | K=1000 B | K=2000 sub | K=2000 B |
|---|---|---|---|---|---|---|---|
| stock fp16 cosine | 1024 | 0.852/0.557/0.181 | 0.847/0.560/0.190 | 0.899/0.640/0.215 | 0.894/0.641/0.231 | 0.920/0.672/0.231 | 0.918/0.671/0.250 |
| fp16 + CSLS | 1026 | 0.880/0.598/0.207 | 0.875/0.597/0.222 | 0.915/0.661/0.229 | 0.912/0.659/0.249 | 0.928/0.685/0.239 | 0.927/0.682/0.262 |
| ITQ-511 | 64 | 0.848/0.554/0.197 | 0.850/0.550/0.217 | 0.901/0.639/0.225 | 0.901/0.633/0.244 | 0.921/0.676/0.236 | 0.918/0.669/0.256 |
| **ITQ-511 + CSLS** | **66** | 0.877/0.595/0.205 | 0.868/0.593/0.219 | **0.917/0.661/0.232** | **0.914/0.660/0.252** | 0.928/0.686/0.239 | 0.926/0.681/0.260 |
| ITQ-256 | 32 | 0.843/0.539/0.193 | 0.844/0.534/0.210 | 0.897/0.629/0.223 | 0.896/0.623/0.242 | 0.920/0.673/0.237 | 0.919/0.666/0.256 |
| **ITQ-256 + CSLS** | **34** | 0.870/0.581/0.203 | 0.863/0.579/0.215 | **0.913/0.658/0.232** | **0.909/0.657/0.253** | 0.926/0.684/0.241 | 0.924/0.680/0.262 |
| mix only | 0 | 0.878/0.590/0.224 | 0.872/0.586/0.248 | 0.918/0.668/0.238 | 0.914/0.660/0.256 | 0.928/0.691/0.242 | 0.927/0.683/0.263 |
| **mix + CSLS** | **0 (+2 for r_t)** | 0.898/0.630/0.225 | 0.889/0.625/0.245 | **0.924/0.681/0.240** | **0.919/0.676/0.259** | 0.930/0.694/0.244 | 0.927/0.687/0.262 |
| fp16 + mix | 1024 | 0.889/0.615/0.217 | 0.884/0.613/0.233 | 0.920/0.669/0.232 | 0.917/0.667/0.253 | 0.930/0.691/0.240 | 0.928/0.686/0.260 |
| fp16 + mix + CSLS | 1026 | 0.906/0.642/0.227 | 0.899/0.639/0.249 | 0.927/0.683/0.240 | 0.923/0.679/0.261 | 0.932/0.697/0.244 | 0.930/0.690/0.264 |
| ITQ-511 + mix | 64 | 0.891/0.609/0.224 | 0.888/0.603/0.247 | 0.921/0.671/0.236 | 0.917/0.664/0.256 | 0.930/0.692/0.243 | 0.928/0.685/0.263 |
| **ITQ-511 + mix + CSLS** | **66** | **0.910/0.649/0.230** | **0.905/0.646/0.249** | **0.928/0.685/0.240** | **0.923/0.680/0.261** | 0.931/0.698/0.244 | 0.929/0.691/0.263 |
| (no prefilter, all 11,210) | – | | | 0.932/0.703/0.244 (sub) | | | |

Findings:
- CSLS adds about +0.016/+0.02/+0.01 at K=1000 to every representation, and +0.03-0.04 sf at K=300.
  The gain holds on held-out half B. With CSLS, ITQ codes match fp16 + CSLS: 66 B gives
  0.917/0.661/0.232 vs 0.915/0.661/0.229 at 1026 B. 34 B gives 0.913/0.658/0.232.
- **ITQ-511 + 0-byte histogram mix + CSLS at shortlist 300 (0.910/0.649/0.230; B: 0.905/0.646/0.249)
  beats stock at shortlist 1000 (0.899/0.640/0.215; B: 0.894/0.641/0.231).** That is 3.3x fewer Stage-2/3
  alignments at 66 B/entry (0.25 B/res at L=268). At K=1000 it reaches 0.928/0.685/0.240, within
  0.004/0.018/0.004 of no prefilter at all.
- The 0-byte mix with CSLS alone at K=1000 is 0.924/0.681/0.240 (B 0.919/0.676/0.259); the mix still
  carries most of the gain. The fp16 vector adds nothing over ITQ-511 in any fusion.
- Every subset-vs-B difference is within the noise and bootstrap intervals (B has about half the
  queries). The weights picked on the subset do not look overfitted.
- Scaling caveats: r_t needs a 200-NN pass over the DB at build time (approximate kNN at 54M). For the
  histogram mix, that pass and the query-time scan both stream all residue codes (about 27 core-s per
  query at 54M, see above), so it is not yet deployable at AFDB scale. ITQ-511 + CSLS alone is (66 B,
  about 0.25 s/query/core).
- Not done: OPQ/RQ + CSLS (the run was stopped when priorities changed); CSLS with k or alpha retuned
  for ITQ or the mix.

## Addendum 2: two-step shortlist that makes the histogram part scalable (s8_twostep.py, s8_twostep.log)
Step 1: ITQ-511 + CSLS over the whole DB keeps the top M. Step 2: only those M are re-ranked by the
ITQ-511 + histogram mix + CSLS fusion (the same score as the one-step row above), and the top K go to
Stage 2/3. e2e is from the all-pairs table. **Caveat: on SCOPe40, M=2000 is 18 % of the DB (M=1000 is
9 %), so these numbers are optimistic for 54M, where M is a fixed count (10k-50k = 0.02-0.1 %).**
M = all (11,210) reproduces the one-step numbers exactly.

ROC5 fam/sf/fold, whole subset [half B]:
| M (step 1) | K=300 | K=1000 |
|---|---|---|
| 1000 | 0.907/0.640/0.224 [0.902/0.638/0.243] | 0.917/0.661/0.232 [0.914/0.660/0.252] (= ITQ-511+CSLS alone) |
| 2000 | 0.909/0.646/0.229 [0.904/0.643/0.248] | 0.925/0.679/0.239 [0.922/0.674/0.260] |
| 3000 | 0.909/0.648/0.230 [0.904/0.645/0.249] | 0.926/0.683/0.240 [0.922/0.678/0.261] |
| 5000 | 0.910/0.649/0.230 [0.905/0.646/0.249] | 0.928/0.685/0.240 [0.923/0.680/0.261] |
| one-step fusion (M = all) | 0.910/0.649/0.230 [0.905/0.646/0.249] | 0.928/0.685/0.240 [0.923/0.680/0.261] |
| stock (fp16 cosine, no CSLS) | 0.852/0.557/0.181 | 0.899/0.640/0.215 [0.894/0.641/0.231] |

For K=300 the pool can be small: M = 3.3·K to 6.7·K (M=1000-2000) already keeps nearly all of the gain.
For K=1000 the pool needs M ≥ 3·K (3000) to stay within 0.002 of one-step.

Step-2 cost per query (zero extra disk; it reads the residue codes Stage 2 needs anyway):
- Lookups ≈ 3 · M · L̄: one unigram and two pair-table lookups per residue (tables 256 + 2·65,536
  entries, fp32 about 0.5 MB, so they fit in L2/L3), plus 3 per-entry scalars (norms and mean terms of
  the centred cosine, kept in RAM or recomputed while streaming).
- Measured per-lookup cost (scanbench, one Zen3 core, sequential codes): about 0.42 ns for the unigram
  and about 0.72 ns for a pair lookup, so about 1.9 ns per residue for all three.
- So step 2 ≈ M · L̄ · 1.9 ns. At L̄=268: M=10k ≈ 2.7 M residues ≈ 8 M lookups ≈ 5 ms per query on one
  core; M=50k ≈ 13 M residues ≈ 40 M lookups ≈ 25 ms. That is under 1/10 of the step-1 ITQ scan at 54M
  (about 0.25 s/query on one core).
- It also has to fetch the M entries' code strings with random access: M·L̄ bytes = 2.7-13 MB per
  query. That is cheap from RAM or page cache, but 10k-50k random reads per query from cold disk.
- The exact sqrt weighting needs each candidate's k-mer counts, i.e. a small per-entry sort or hash
  (about L̄ operations) rather than a pure linear table sum. That is the same order of cost. It was
  evaluated in numpy (exactly), not timed in C.

Still open at 54M:
- The fusion's CSLS term r_t (and the histogram centring mean) need a build-time pass. r_t is a
  200-nearest-neighbour mean in the fused representation; at 54M that needs approximate kNN, e.g.
  computing it on the ITQ-511 neighbours only (not tested).
- The right M at 54M can only be guessed from here. Because SCOPe40's M is a large fraction of the DB,
  the step-1 recall at a fixed M of 10k-50k on AFDB is unmeasured.
