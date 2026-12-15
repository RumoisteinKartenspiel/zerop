# Phase 2: GPU engine speed (status: mostly done, 2026-12-15 17:50; gate partly met)

Engine: `cpp/zerop_fe_gpu.cu` (copy of the stock `sw_fast_0p_gpu.cu` plus the additions below); frozen binaries
used by the queue jobs: `zerop_master/bin_fe/zerop_fe_gpu_v{1,2,3}`. Patch scripts that made each change are in
this directory (`patch1..4.py`). All numbers are **measured** on the A40 (GPU 6), SCOPe40 all 11,211 queries,
harness metric (exclusive ROC5 family/superfamily/fold), run records in `zerop_master/phase2/runs/`.

## What was added
- `--gate-thresh T [--gate-mode sqrt_minl|sqrt_lq|raw]`: rescoring gate of the CPU engine. A pair whose Stage-2
  score s fails `s / sqrt(min(Lq, Lt)) >= T` is not rescored in 3D; it keeps a negative tail score
  `-1/(1 + 0.01 max(F, 0))` ordered by its forward score F, below every rescored pair. `--gate-two-pass` (forward-only
  pass, reverse only for forward survivors) exists but is slower on the GPU (the forward pass keeps 70 % of pairs at
  T = 43.3 and the v2 kernel already packs forward and reverse in one DPX lane pair) and is off.
- `--cands-tsv FILE`: replaces Stage 1 by given candidate lists. `--s1-extra T Q`: adds a second fp16 GEMM block to
  the Stage-1 score (summed vector t0 + w·z3, see phase 1). `--s1-bias F32`: subtracts a per-target term (CSLS).
- `--len-norm P` (score / Lq^P), output in a background writer thread, stage-3 profiling timers, gate counters.

## Checks
- No gate: metrics identical to stock (sub 0.899/0.640/0.215; all 0.887/0.622/0.204); 104–107 s vs stock 110 s.
- Gate: **scores of all kept pairs are identical** to the ungated run (499,562 of 499,562 on the subset at T = 43.3).
- `--s1-extra` reproduces `--cands-tsv` with the same lists (0.910/0.665/0.234 both; 11,121,830 vs 11,121,840
  rescored pairs: fp16 ties).
- `--tm-fast1` changes no metric in any run (K 300–3000, with and without gate) and saves 10–25 % → default.

## Gate sweep (stock Stage 1, K = 1000, tm-fast1)
| T | wall s | ms/q | pairs rescored | ROC5 |
|---|---|---|---|---|
| none | 80.5 | 7.2 | 11.11 M | 0.887/0.622/0.204 |
| 25 | 64.8 | 5.8 | 6.58 M | 0.887/0.622/0.205 |
| 35 | 54.1 | 4.8 | 4.24 M | 0.887/0.621/0.204 |
| 43.3 | 46.7 | 4.2 | 2.78 M | 0.885/0.619/0.202 |
| 50 | 44.8 | 4.0 | 1.97 M | 0.884/0.614/0.199 |
(T chosen on all queries here; to be re-checked on DEV in the split evaluations.)

## Gate verdict
- Literal gate (≤ 4 ms/query with ROC5 within 0.002 of stock, stock Stage 1): **not met** — 4.8 ms at -0.001
  (T = 35), 4.2 ms at -0.003 (T = 43.3). Stage 2 at K = 1000 alone is ~2.5 ms/query (42 GCUPS).
- With the phase-1 Stage 1 (native, `--s1-extra`, DEV-fitted 3Di vector) the time target is met with better
  accuracy: **K = 500, T = 35: 31.9 s = 2.85 ms/query, 0.893/0.633/0.226** (stock 9.8 ms, 0.887/0.622/0.204).
  K = 2000, T = 35: 6.9 ms, 0.919/0.684/0.239.
- Not done: single Smith-Waterman per pair (stage 3 recomputes SW with traceback: 1.5 s of 4.3 s stage 3 on the
  subset at T = 43.3), length sorting for GCUPS, `Lq^0.25` normalisation test.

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

## Gate threshold on DEV only (stock Stage 1, K1000, tm-fast1; measured 2026-12-15)

| T | wall s (all) | stage 3 s | DEV ROC5 | TEST ROC5 |
|---|---|---|---|---|
| 0 | 80.5 | 50.5 | 0.8994/0.6321/0.2614 | 0.8828/0.6181/0.1797 |
| 25 | 64.8 | 31.8 | 0.8994/0.6320/0.2613 | 0.8829/0.6182/0.1808 |
| 30 | 68.5 | 27.2 | 0.8991/0.6318/0.2612 | 0.8827/0.6178/0.1811 |
| 35 | 54.1 | 21.5 | 0.8983/0.6314/0.2609 | 0.8824/0.6174/0.1807 |
| 40 | 51.3 | 17.7 | 0.8976/0.6306/0.2597 | 0.8816/0.6164/0.1799 |
| 50 | 44.8 | 12.1 | 0.8954/0.6256/0.2538 | 0.8792/0.6100/0.1764 |

DEV loss vs T = 0 at T = 35: −0.0011/−0.0007/−0.0005; at T = 40: −0.0018/−0.0015/−0.0017 (both inside the 0.002
gate; 35 keeps a margin). T = 35, first picked on all queries, is consistent with a DEV-only choice; frozen.
(Wall times are single runs and include run-to-run noise, e.g. T = 30 > T = 25.)
