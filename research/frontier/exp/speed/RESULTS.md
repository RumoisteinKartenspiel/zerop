# speed: where stock 0p spends its time, and a code-profile SW kernel (interim, measured so far)

The machine was heavily loaded (load average 40 to 150 on 32 threads). Shares and ratios are reliable; absolute
seconds are not. CPU: Zen 3, AVX2 only (`sw_fast_0p_mmap --has-vnni256` prints 0, so `--isa vnni256` is unavailable).

## Part A: stock time split (2,000 subset, 4 threads, instrumented copy engine/sw_prof, output identical to stock)
engine/patch_timing.py adds rdtsc counters per section. Print the split with splitA.py; raw data in runs/partA.jsonl.

| section (share of Stage-2 thread time) | r3d0 | r3d1 |
|---|---|---|
| unary build (55-D int8 dot per cell) | 55.4% | 18.4% |
| forward Farrar SW | 24.3% | 11.0% |
| reverse SW (stops early in r3d1) | 19.6% | 6.2% |
| traceback | - | 12.7% |
| lDDT | - | 9.1% |
| TM-score | - | 42.2% |
| emit + query-profile init | 0.6% | 0.3% |
Stage 1 takes 0.2 to 3 s of the 115 to 330 s total. With --rescore3d, 99% of pairs (1.98M of 2M) go to 3D rescoring.
Cells per pass: 8.88e10 (mean query length 177, mean target length 226, 1,000 targets per query).

## Option sweep (stock binary, 3 threads; ROC5 fam/sf/fold, total CPU seconds)
| setting | ROC5 | CPU s |
|---|---|---|
| r3d1 k1000 | 0.899/0.640/0.215 | 476 |
| r3d1 --tm-fast1 | 0.899/0.640/0.215 | 463 |
| r3d1 k300 | 0.852/0.557/0.181 | 202 |
| r3d1 k100 | 0.789/0.455/0.132 | 76 |
| r3d0 k1000 | 0.881/0.596/0.180 | 183 |
| r3d0 k300 | 0.842/0.534/0.158 | 63 |
| r3d0 k100 | 0.784/0.444/0.121 | 24 |
Still running: vec3d, gate (sqrt_minl 17.6/28.9/43.3/61.8, raw 335, sqrt_lq 26.9, ka_log 304; thresholds are the
25/50/75/90% quantiles of the r3d0 score per mode), skip-rev-early, isa, and 1-thread profiles (sweepA.sh -> logs/sweepA.log).

## Part B: code-profile kernel (src/cpk.cpp, which includes the stock source so both run in one binary)
Codes: spherical k-means with 255 clusters plus a zero code (kmeans_codes.py), fitted on the residues of a random half
of the domains. The dot-product RMSE against random queries is 0.098 on the fitted half and 0.098 on the held-out half
(the true dot has SD 0.259). Mean centroids beat unit centroids (RMSE 0.098 vs 0.107, and unit centroids add a +0.018 bias).
Kernel cell: Pc[code][i] + Pa[aa][i] (comp-bias folded into Pa, one Pa per direction), integers scaled as in stock
(S = 16/2.1, gap open 160, gap extend 16). `cpk check`: 16-bit striped, 8-bit striped and inter-query 16-bit kernels
give 0 mismatches against the scalar reference. An exact int32 fallback handles int16 saturation (20 of 2M pairs).

Single thread, same 100k pairs, 5 reps alternating, median CPU time (logs/bench_q100_s8default.log):
| kernel | CPU s | pair-GCUPS (fwd+rev) | vs stock |
|---|---|---|---|
| stock (unary + fwd + rev) | 9.08 | 0.50 | 1.00x |
| code16 striped | 3.92 | 1.16 | 2.32x |
| code8 striped (s8 = S/4), 16-bit fallback | 4.21 | 1.09 | 2.16x (fwd falls back in 78% of pairs, rev in 57%) |
Stock component split: unary 5.25 s, fwd 1.95 s, rev 1.88 s. code16 forward alone takes 2.31 s, so the speed-up comes
from removing the unary build; the striped recurrence itself is the floor. Profile build for 100 queries: 0.17 s.

Accuracy on the stock r3d0 shortlists, with comp-bias, like-for-like with stock r3d0 (evalB.py, runs/partB.jsonl):
| scorer | ROC5 fam/sf/fold | sens@FDR1/5/10 |
|---|---|---|
| stock r3d0 | 0.881/0.596/0.180 | 0.086/0.263/0.336 |
| code16 K256, mean centroids | 0.861/0.544/0.155 | 0.103/0.213/0.274 |
|  ...queries in the fit half / held-out half | 0.857/0.537/0.158 / 0.865/0.552/0.152 | |
Still running (variantsB.sh): unit centroids, no-bias, code8 at s8 0.476/0.952/1.905, and three 1 B/res designs
(no aa stored with E[B62|code]; joint descriptor+aa k-means with w=1, where each code fixes the aa; w=0.5).

## Part C: bytes per query and full scan at 54M entries x 268 residues (estimates)
- Stock 0PDBv4: Stage 1 scans 1024 B/entry, 55 GB per query (shared only if queries are batched). Stage 2 reads
  1000 x 268 x 72 B/res (55 feat + 4 rscale + 1 aa + 12 CA) = 19 MB of random reads. The whole DB is about 1.04 TB.
- Upstream plan: the same 55 GB Stage-1 scan, then 1000 x 268 x 7 B = 1.9 MB, plus recomputing descriptors for 268k residues per query.
- 1 B/res codes: 268 KB per query for Stage 2 (+1.6 MB CA at 6 B/res for rescoring). The full code DB is 14.5 GB
  (29 GB with a separate aa byte; 14.5 GB with joint codes) and fits in RAM.
- Full scan with no prefilter: 54M x 268 x 268 = 3.9e12 cells per query (x2 for reverse). code16 runs at
  1.16e9 pair-cells/s per core, so about 56 min per query on one core and about 3.5 min on 16 cores. A 1 s query would need
  3.9e12 pair-cells/s, about 3,400 times one core. That is GPU territory, so a full scan is not viable on CPU; keep a prefilter.
  The inter-query kernel (`cpk iq`, 16 queries per vector, no lazy-F) passes the correctness check, but its throughput was not measured yet.
