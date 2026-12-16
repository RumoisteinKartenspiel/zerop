# Phase 0: baselines, benchmark sets, split (status: done except quiet-machine CPU timing repeats; updated 2026-12-15)

All numbers here are **measured** on gpu-m1 (A40, GPU 6; CPU numbers use 16 threads) on 2026-12-15, unless marked
otherwise. Run records (command, wall, timing JSON, peak VRAM, metrics) are in
`/home/noahh/frontier_testbed/zerop_master/phase0/runs/*.json`.

## Benchmark sets
- SCOPe40 (2.08): 11,211 domains in the stock DB; the paper's 11,202 set = minus 7 Cα-only domains (found exactly:
  Foldseek's reconstructed backbone atoms have serial 0 and B 20.00 — d1c53a_, d1mlia_, d1qcrd2, d2at2a2, d2dtra3,
  d2ilaa_, d2mysb_) and minus 2 "short/incomplete" chains that the paper does not name; we take the two shortest,
  d2ciob_ (5 res) and d1bi6.2 (11 res) — an assumption.
- Fold-disjoint split (seed 20261215, folds shuffled, ~1/3 to DEV): 1,194 folds; **DEV 392 folds / 3,388 domains**
  (all fitting and tuning), **TEST 802 folds / 7,814 domains** (all claims). Files: `scope11202_{all,dev,test}.txt`,
  `scope_split_folds.tsv` (here and in `paper/data/`). The paper's q1000 query lists are not published.
- CATH S40 v4.2.0: 30,744 domains (exactly the paper's count); our 1,000-query panel (uniform, seed 20261215, 273
  topologies) — helper write-up `zerop_master/h_cath/RESULTS.md`.
- Alignment: MALIDUP (241 pairs) and MALISAM (130) complete; HOMSTRAD: own random 800-pair panel —
  `zerop_master/h_aln/RESULTS.md`.
- Evaluator `zeval.py`: exclusive positives (family = same family; superfamily = same superfamily, other family;
  fold = same fold, other superfamily; FP = other fold), inclusive variant, ROC1/ROC5, sensitivity at FDR,
  10,000-replicate paired cluster bootstrap over folds.

## Upstream 0p (ronboger/zerop 71130bf; `cpp/` identical to our fork point), SCOPe40 all 11,211 queries
Stock flags (`--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --rev --comp-bias`), harness
metric (all 11,211 queries, exclusive), ROC5 family/superfamily/fold:

| setting | aa weight | wall (s) | ms/query | ROC5 |
|---|---|---|---|---|
| GPU K=1000, rescore3d (3 reps) | 1.4 | 110.3 / 110.3 / 110.7 | 9.8 | 0.887/0.622/0.204 |
| GPU K=1000, rescore3d (3 reps) | 0 | 112.2 / 113.1 / 112.0 | 10.0 | 0.881/0.615/0.203 |
| GPU K=1000, no rescore3d | 1.4 | 32.5 | 2.9 | 0.868/0.580/0.169 |
| GPU K=1000, no rescore3d | 0 | 32.4 | 2.9 | 0.858/0.565/0.166 |
| CPU 16 thr K=1000 rescore3d (2 reps) | 1.4 | 168.9 / 169.9 | 15.1 | 0.887/0.622/0.204 |
| CPU 16 thr K=1000 rescore3d (2 reps) | 0 | 173.9 / 171.5 | 15.4 | 0.881/0.615/0.203 |
| CPU 16 thr K=500 rescore3d tm-fast1 | 1.4 | 71.0 / 70.7 | 6.3 | 0.862/0.576/0.187 |
| GPU K=300 / tm-fast1 | 1.4 | 42.6 / 33.7 | 3.8 / 3.0 | 0.836/0.536/0.170 (both) |
| GPU K=500 / tm-fast1 | 1.4 | 62.0 / 49.3 | 5.5 / 4.4 | 0.862/0.576/0.187 (both) |
| GPU K=2000 | 1.4 | 194.1 | 17.3 | 0.907/0.658/0.219 |
| GPU K=5000 | 1.4 | 407.6 | 36.4 | 0.920/0.684/0.233 |

Findings:
1. The A40 reference numbers reproduce exactly (sub 20.6 s, all 110 s, 0.887/0.622/0.204), and CPU and GPU engines give
   identical metrics.
2. **Accuracy is limited by the Stage-1 shortlist**: ROC5 rises monotonically with K up to 0.920/0.684/0.233 at
   K=5000 (close to the paper's exhaustive +seq 0.912/0.688/0.235); time grows linearly with K.
3. `--tm-fast1` leaves every metric unchanged (K=300, 500) and saves 20 % of wall time → default in our engine.
4. Rescore3d is the largest single cost: 32 s → 110 s at K=1000.

## Exhaustive 0p (paper headline reproduction) and Foldseek

| setting | wall s | ms/query | ROC5 all (11,202) | ROC5 TEST |
|---|---|---|---|---|
| 0p GPU exhaustive, +seq (aa 1.4) | 698 | 62 | 0.923/0.690/0.235 | 0.919/0.681/0.209 |
| 0p GPU exhaustive, structure only (aa 0) | — | — | 0.914/0.679/0.233 | 0.911/0.670/0.208 |
| paper (published, its own query panel) | — | — | 0.912/0.688/0.235 (+seq) | — |

Reproduction: superfamily and fold within 0.002 of the published values; family +0.011 (different query panel:
the paper's q1000 lists are not public; we use all 11,202). The 0.003 gate is met for superfamily/fold only.

| Foldseek d609cff mode (16 threads) | wall s (rep 1 / rep 2) | ROC5 all | ROC5 TEST | ROC5 DEV |
|---|---|---|---|---|
| fs_default_aa | 76 / 84 | 0.860/0.580/0.145 | 0.859/0.566/0.124 | 0.863/0.614/0.197 |
| fs_default_3di | 94 / 108 | 0.840/0.560/0.151 | 0.839/0.544/0.131 | 0.842/0.599/0.200 |
| fs_einf_aa | 122 | 0.861/0.580/0.145 | 0.860/0.567/0.123 | 0.863/0.614/0.197 |
| fs_exh_aa | 570 / 714 | 0.899/0.616/0.160 | 0.897/0.602/0.136 | 0.904/0.649/0.217 |
| fs_exh_3di | 1031 | 0.863/0.586/0.167 | 0.862/0.571/0.144 | 0.866/0.624/0.223 |

Foldseek is evaluated with our evaluator on its bit score (all hits, `-a`). Repeat-2 timings ran next to other jobs
(no load log; to be repeated on a quiet machine). Foldseek's paper reports sensitivity up to the first FP rather
than ROC5, so there is no directly comparable published number; sensitivities are in the run records.

## TEST folds (7,814 queries), exclusive ROC5 with 95 % fold-cluster bootstrap CIs (measured 18:15, `bin/headline.py`)

| run | TEST ROC5 fam | sf | fold | Δ vs up_gpu_all_k1000_r3d1_aa1.4_1 (fam / sf / fold) | Δ vs up_gpu_all_dense_r3d1_aa1.4 (fam / sf / fold) |
|---|---|---|---|---|---|
| up_gpu_all_k1000_r3d1_aa1.4_1 | 0.883 [0.860, 0.905] | 0.618 [0.555, 0.683] | 0.180 [0.143, 0.221] | — | -0.037 [-0.048, -0.027] / -0.063 [-0.077, -0.050] / -0.029 [-0.053, -0.011] |
| up_gpu_all_dense_r3d1_aa1.4 | 0.919 [0.902, 0.937] | 0.681 [0.614, 0.748] | 0.209 [0.166, 0.260] | +0.037 [+0.027, +0.048] / +0.063 [+0.050, +0.077] / +0.029 [+0.011, +0.053] | — |
| fe3_all_k500_sx0.5_cs0.5k50_g35_tmf | 0.904 [0.885, 0.923] | 0.652 [0.584, 0.721] | 0.212 [0.166, 0.270] | +0.021 [+0.012, +0.031] / +0.034 [+0.022, +0.046] / +0.033 [+0.009, +0.065] | -0.016 [-0.021, -0.010] / -0.030 [-0.040, -0.019] / +0.004 [-0.014, +0.024] |
| fe3_all_k1000_sx0.5_cs0.5k50_g35_tmf | 0.914 [0.896, 0.932] | 0.673 [0.605, 0.740] | 0.216 [0.170, 0.272] | +0.031 [+0.022, +0.041] / +0.055 [+0.044, +0.067] / +0.036 [+0.014, +0.067] | -0.006 [-0.008, -0.003] / -0.008 [-0.015, -0.002] / +0.007 [-0.005, +0.022] |
| fe3_all_k2000_sx0.5_cs0.5k50_g35_tmf | 0.919 [0.902, 0.937] | 0.681 [0.614, 0.747] | 0.215 [0.171, 0.270] | +0.036 [+0.027, +0.047] / +0.063 [+0.051, +0.075] / +0.036 [+0.016, +0.063] | -0.000 [-0.001, +0.001] / -0.000 [-0.004, +0.003] / +0.007 [+0.000, +0.015] |
| up_gpu_all_dense_r3d1_aa0 | 0.911 [0.891, 0.930] | 0.670 [0.603, 0.737] | 0.208 [0.164, 0.260] | +0.028 [+0.018, +0.038] / +0.052 [+0.038, +0.066] / +0.028 [+0.009, +0.053] | -0.009 [-0.012, -0.006] / -0.011 [-0.016, -0.008] / -0.001 [-0.004, +0.002] |
| up_gpu_all_k1000_r3d1_aa0_1 | 0.877 [0.853, 0.900] | 0.612 [0.548, 0.677] | 0.179 [0.142, 0.220] | -0.006 [-0.008, -0.004] / -0.006 [-0.009, -0.004] / -0.001 [-0.003, +0.001] | -0.043 [-0.054, -0.032] / -0.070 [-0.083, -0.057] / -0.030 [-0.053, -0.012] |

Timing: query vectors precomputed (in the DB) for every run, 0p and ours alike; query-side cost measured separately: features + t0 2.97 ms/query single-thread (0.23 ms wall on 16 threads), 3Di vector 0.27 ms/query single-thread (Python) / ~1 ms (C++ zerop_z3, unvectorised).

### Foldseek on TEST folds with CIs, paired vs 0p default (measured 2026-12-15, `bin/headline.py`)

| run (excl) | TEST ROC5 fam | sf | fold | Δ vs up_gpu_all_k1000_r3d1_aa1.4_1 (fam / sf / fold) |
|---|---|---|---|---|
| up_gpu_all_k1000_r3d1_aa1.4_1 | 0.883 [0.860, 0.905] | 0.618 [0.555, 0.683] | 0.180 [0.143, 0.221] | — |
| fs_default_aa | 0.859 [0.833, 0.885] | 0.566 [0.500, 0.636] | 0.124 [0.093, 0.159] | -0.024 [-0.037, -0.011] / -0.052 [-0.072, -0.032] / -0.056 [-0.075, -0.035] |
| fs_default_3di | 0.839 [0.810, 0.866] | 0.544 [0.478, 0.614] | 0.131 [0.099, 0.168] | -0.044 [-0.060, -0.030] / -0.074 [-0.095, -0.053] / -0.049 [-0.070, -0.022] |
| fs_exh_aa | 0.897 [0.875, 0.920] | 0.602 [0.535, 0.673] | 0.136 [0.103, 0.175] | +0.015 [+0.004, +0.027] / -0.016 [-0.032, +0.002] / -0.044 [-0.062, -0.024] |
| fs_exh_3di | 0.862 [0.835, 0.888] | 0.571 [0.503, 0.642] | 0.144 [0.108, 0.186] | -0.021 [-0.035, -0.007] / -0.047 [-0.067, -0.027] / -0.036 [-0.058, -0.010] |
| fe3_all_k1000_sx0.5_cs0.5k50_g35_tmf | 0.914 [0.896, 0.932] | 0.673 [0.605, 0.740] | 0.216 [0.170, 0.272] | +0.031 [+0.022, +0.041] / +0.055 [+0.044, +0.067] / +0.036 [+0.014, +0.067] |

Inclusive-positive version of the headline table: `zerop_master/paper_tables/scope_test_headline_incl.md` (paper Table S4).

## Foldseek-GPU as a first-class Foldseek row (owner 08:10; `jobs/p0_fsgpu_bench.sh`, GPU 6, 08:03-09:06 UTC)
Official foldseek-gpu da3e122 (`foldfusion_master/tools/bin/foldseek-gpu`). Database GPU-resident via `foldseek-gpu
gpuserver <db>_pad_ss --max-seqs M` and searches with `--gpu 1 --gpu-server 1 --threads 16 -a` (exact command line in each
record `phase0/foldseek_gpu/*_r?.json`). The ungapped 3Di+AA prefilter runs on the GPU, the gapped alignment
(`structurealign`) on 16 CPU threads. Timed repeats only while GPU 6 was idle (utilisation <= 2 %); a FoldFusion CPU-bound
job held an idle 530 MiB context on GPU 6 throughout (recorded as other_gpu6_procs_end = 1); host load 75-91 of 192 cores.

| Benchmark | Setting | ms/query (3 reps) | ROC5 | sens@FDR 1/5/10 % |
|---|---|---|---|---|
| SCOPe40 TEST (fam / sf / fold) | default | 6.43 / 6.57 / 6.74 | 0.879 / 0.573 / 0.125 | 0.216 / 0.356 / 0.406 |
| | default -e inf | 10.5 (median) | 0.880 / 0.574 / 0.125 | same |
| | --max-seqs 11211 -e inf (all targets) | 56.2 (median) | 0.897 / 0.602 / 0.136 | 0.214 / 0.356 / 0.411 |
| CATH S40 (S35 / H / T) | default | 7.44 (r1) | 0.983 / 0.627 / 0.092 | 0.097 / 0.329 / 0.388 |
| | default -e inf | 11.2 | 0.983 / 0.628 / 0.093 | |
| | --max-seqs 30744 -e inf | 141.3 | 0.992 / 0.680 / 0.111 | 0.096 / 0.356 / 0.437 |

Paired differences (ours minus Foldseek-GPU; fold-cluster resp. topology-cluster bootstrap, 10,000 replicates):
SCOPe40 TEST, our tool default: vs default +0.040 [+0.029, +0.054] / +0.108 [+0.087, +0.130] / +0.100 [+0.076, +0.130];
vs max-seqs-all -e inf +0.023 [+0.014, +0.033] / +0.079 [+0.061, +0.098] / +0.089 [+0.066, +0.119]. Foldseek-GPU at its
largest setting equals Foldseek CPU exhaustive (Δ <= 0.001). CATH, ours K1 1000 (0.721 / 0.153): vs default +0.094
[+0.074, +0.116] H / +0.061 [+0.040, +0.092] T; vs max-seqs-all +0.041 [+0.026, +0.060] / +0.041 [+0.027, +0.064].
At 1 % FDR Foldseek-GPU's sensitivity is slightly higher than ours on SCOPe40 TEST (0.216 vs 0.206).
Rows: `phase0/paper_rows/tab2_head_to_head.csv` (`phase0/fsgpu_rows.py`); notebook Table 2a and Fig. 3 points.
