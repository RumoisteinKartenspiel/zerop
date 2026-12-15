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
