# Phase 8: head-to-head (status: DRAFT 2026-12-15; GPU timing repeats and CPU-16 runs of ours queued)

Same machine (gpu-m1: A40 GPU 6, EPYC 7643), same day (2026-12-15). GPU times: engine wall time for all queries with
query vectors precomputed (0p and ours alike; query-side vectors cost 0.23 ms/query on 16 threads for t0 + features
and about 0.1 ms for the 3Di vector). CPU: 16 threads. ROC5 exclusive, family / superfamily / fold.

## SCOPe40, TEST folds (7,814 queries; 95 % CIs in paper Table 1b)

| tool / setting | hardware | ms/query (all 11,202) | TEST ROC5 |
|---|---|---|---|
| ours fast (K500) | GPU | 2.7 | 0.904/0.652/0.212 |
| ours default (K1000) | GPU | 4.1 | 0.914/0.673/0.216 |
| ours sensitive (K2000) | GPU | 6.8 | 0.919/0.681/0.215 |
| 0p default (K1000) | GPU | 9.8 | 0.883/0.618/0.180 |
| 0p default (K1000) | CPU 16 | 15.1 | same |
| 0p exhaustive +seq | GPU | 62 | 0.919/0.681/0.209 |
| Foldseek default 3Di+AA | CPU 16 | 6.8 (76 s) | 0.859/0.566/0.124 |
| Foldseek exhaustive 3Di+AA | CPU 16 | 51 (570 s) | 0.897/0.602/0.136 |
| ours (K1000) on CPU 16 | CPU 16 | pending (p8_cpu16_ours) | pending |

## CATH S40 (q1000; S35 / H / T)

| tool / setting | ms/query | ROC5 H / T | Δ vs ours K1000 |
|---|---|---|---|
| ours K1000 | 5.0 | 0.708 / 0.147 | — |
| ours K2000 | 7.4 | 0.724 / 0.150 | — |
| 0p default K1000 | 9.4 | 0.652 / 0.121 | H −0.055 [−0.066, −0.045], T −0.026 |
| 0p exhaustive | 140 | 0.731 / 0.149 | vs K2000: H +0.007 [−0.002, +0.016], T −0.001 |
| Foldseek exhaustive 3Di+AA | — | 0.680 / 0.111 | H −0.028 [−0.049, −0.011], T −0.036 |

## Size (SCOPe40, 11,211 entries, 1,949,312 residues; file sizes measured 2026-12-15)

| database | bytes | B/res (mean L 174) |
|---|---|---|
| Foldseek DB (aa + 3Di + Cα + headers + indices, no prefilter index) | 16,561,277 | 8.50 |
| 0p search DB, expanded (features u8, Cα, aa, vectors) | 152,541,176 | 78.3 |
| zerop_compact store (upstream compact format + vectors) | 15,500,712 | 7.95 |
| our codec (phase 5; incl. aa, names, 128 B index) | — | 1.79 at L = 268 (TEST-fold measurement) |

The expanded search DB is what both 0p and our engine read at search time; the compact formats are storage /
distribution formats that are expanded once (phase 5 section 10).

Open: Foldseek timings on a quiet machine with load log; ours on CPU 16; HOMSTRAD/MALIDUP/MALISAM alignment
quality of ours (the engine's alignment is 0p's, so identical by construction for rescored pairs; to be stated
with the helper's numbers); AFDB-scale timing (Stage-1 scan at 54 M from p3_s1_scan_timing).

## At scale: 300 TEST queries vs SCOPe40 + 0.5 M AFDB distractors (measured 2026-12-15)

Recall of exclusive SCOPe positives in the final top 100 / 300 / 1000 (family; superfamily; fold):

| tool | final list from | top 100 | top 1000 | time |
|---|---|---|---|---|
| ours (sum + CSLS Stage 1, K = 1000, 0p alignment + rescoring) | shortlist 1000 | 0.750; 0.447; 0.077 | 0.856; 0.648; 0.314 | GPU, not yet timed at this size |
| 0p (t0, K = 1000) | shortlist 1000 | 0.678; 0.378; 0.056 | 0.740; 0.492; 0.194 | GPU, not yet timed |
| Foldseek default 3Di+AA (16 threads) | its prefilter + alignment | 0.547; 0.215; 0.010 | 0.668; 0.336; 0.050 | 11.2 s / 300 q = 37 ms/q (load avg 40) |

The same 300 queries against SCOPe40 alone give Foldseek 0.870; 0.644; 0.213 (top 100): every tool loses
positives with distractors, and ours keeps the most. Foldseek exhaustive and 7.5 M: p8_fs_scale (running).

## CPU, 16 threads (measured 2026-12-15 19:14-19:25 by `date`; shared machine, 1-min load 27.6-50.5 of 192 cores, logged in phase8/runs/machine_load.txt; quiet-machine repeat still to do)

All 11,211 SCOPe40 queries; upstream 0p CPU engine (`sw_fast_0p_mmap`, int8 AVX2) for stages 2-3; our Stage 1
(t0 + 0.5 z3 − 0.5 r_t) given as candidate lists; Stage-1 CPU time 6.74 s wall for all queries (make_cands, 16 threads,
incl. I/O) added to every row. Two repeats each; TEST ROC5 (exclusive) with fold-bootstrap 95 % CI.

| Run | ms / query (2 repeats) | TEST ROC5 family | superfamily | fold |
|---|---|---|---|---|
| 0p stock K1000 (aa 1.4) | 15.1 / 15.2 | 0.883 | 0.618 | 0.180 |
| 0p stock K500 tm-fast1 | 6.3 / 6.3 | 0.856 | 0.572 | 0.165 |
| ours K500 (gate 35, skip-rev-early, tm-fast1) | 4.73 / 4.80 | 0.904 [0.885, 0.923] | 0.652 [0.584, 0.721] | 0.212 [0.167, 0.270] |
| ours K1000 | 7.93 / 7.95 | 0.914 [0.896, 0.932] | 0.673 [0.605, 0.740] | 0.216 [0.170, 0.272] |
| ours K2000 | 13.11 / 12.95 | 0.919 [0.902, 0.937] | 0.681 [0.614, 0.748] | 0.215 [0.171, 0.270] |

On CPU our K500 is faster than stock 0p K500 and more accurate than stock 0p K1000 at a third of its time.

## Engine at 0.5 M AFDB entries (measured 2026-12-15 20:50, A40 GPU 6 alone (41 GCUPS), 300 TEST queries, K1000, 3 repeats)

| Run | wall ms / query (r1/r2/r3, incl. DB load) | engine-internal ms / query | stage 1 / stage 2 ms per query, stage 3 total |
|---|---|---|---|
| 0p (t0 Stage 1, stock) | 21.0 / 21.7 / 21.8 | 18.4 / 18.2 / 18.1 | 0.52 / 3.5, 2.6 s |
| ours (sum + CSLS, gate 35, tm-fast1) | 16.9 / 16.9 / 16.7 | 13.6 / 13.4 / 13.4 | 0.53 / 2.9, 1.0 s |

Ours is 1.3x faster at 0.5 M with more positives in the final list (phase 1, 1d: superfamily top 100 0.447 vs 0.378). About
10 ms per query of the internal time is fixed per run (moving the 0.5 M-entry DB to the device, amortised over only 300
queries). A first measurement at 20:08 (ours 22-24 ms, 0p 33-41 ms) was taken while another job shared GPU 6 and is
superseded (records in `phase8/scale_engine/shared_gpu6/`). Records: `phase8/scale_engine/*.json`.

## The released tool (`scripts/zerop_fe.py`, final-z3 on by default), SCOPe40 all-vs-all, GPU 6 alone (20:50)

| Mode | engine ms / query | ROC5 all queries | TEST ROC5 |
|---|---|---|---|
| fast (K500) | 2.78 | 0.909/0.659/0.240 | 0.904/0.653/0.218 |
| default (K1000) | 4.17 | 0.918/0.681/0.247 | 0.915/0.674/0.223 |
| sensitive (K2000) | 6.79 | 0.923/0.692/0.249 | 0.920/0.683/0.225 |

Query preparation (query DB + 3Di vectors) adds ~9 s per 11,211 queries (0.8 ms/query) on the CPU.

## Timing repeats, SCOPe40 all-vs-all, A40 GPU 6 alone (measured 2026-12-15 20:29-20:43; 41 GCUPS in every run)

| K | engine ms / query, r1 / r2 / r3 |
|---|---|
| 500 | 2.72 / 2.67 / 2.68 |
| 1000 | 4.19 / 4.15 / 4.15 |
| 2000 | 6.77 / 6.76 / 6.76 |

(engine v3 without final-z3; with final-z3, v5: K1000 4.26, K2000 6.76 ms.) Query-vector preparation is not included.

## Foldseek recall-vs-time points at scale (measured 2026-12-15 21:40-21:46, 16 threads, shared machine: 1-min load 35-64 of 192)

Same 300 TEST queries, SCOPe40 + nested AFDB subset; superfamily recall (exclusive SCOPe positives) in the top 100 / 300 / 1000;
ms/query = search wall time / 300 (prefilter + alignment, convertalis excluded). `jobs/p8_fs_curve.sh`; Foldseek's default
sensitivity is -s 9.5, so the -s 9.5 rows repeat the default (and agree with it to 0.001).

| Setting | 0.5 M: superfamily | ms/q | 7.5 M: superfamily | ms/q |
|---|---|---|---|---|
| -s 4 | 0.164 / 0.209 / 0.226 | 16 | 0.036 / 0.060 / 0.114 | 90 |
| default (-s 9.5) | 0.215 / 0.309 / 0.336 | 37 | 0.056 / 0.088 / 0.143 | 364 |
| -s 9.5 --max-seqs 10000 -e 10 | 0.244 / 0.389 / 0.494 | 81 | 0.059 / 0.093 / 0.184 | 439 |
| -s 9.5 --max-seqs 30000 -e 10 | 0.258 / 0.413 / 0.548 | 164 | 0.063 / 0.096 / 0.191 | 622 |
| -s 9.5 --max-seqs 100000 -e 10 | 0.262 / 0.422 / 0.572 | 321 | 0.065 / 0.101 / 0.201 | 961 |
| exhaustive (-e 10 at 7.5 M) | 0.274 / 0.446 / 0.624 | 2,733 | 0.070 / 0.104 / 0.214 | 9,071 |

(--max-seqs 30k / 100k rows: `p8_fs_curve2`, 21:47-22:00, load 57-69.) For comparison, ours end to end (K1000, GPU): 0.447 / 0.580 / 0.648
at 0.5 M and 0.174 / 0.287 / 0.393 at 7.5 M. Caveat: Foldseek's E-value grows with database size, so at 7.5 M its
reported list is cut by -e 10 before 1000 hits for many queries; this is how the tool behaves at that size, not a
setting we tuned.

## Tool timings with spread (WCCN default, engine v6; A40 GPU 6 alone; 3 runs: 22:06 p7_tool_wccn2, 22:09-22:15 p8_gpu6_reps)

| Mode | engine ms/query, runs 1 / 2 / 3 | mean (range) | all queries ROC5 (cross-fitted) | TEST ROC5 |
|---|---|---|---|---|
| fast (K500) | 2.74 / 2.67 / 2.68 | 2.70 (2.67-2.74) | 0.919 / 0.679 / 0.246 | 0.915 / 0.670 / 0.222 |
| default (K1000) | 4.08 / 4.07 / 4.09 | 4.08 (4.07-4.09) | 0.923 / 0.691 / 0.249 | 0.920 / 0.681 / 0.225 |
| sensitive (K2000) | 6.46 / 6.48 / 6.48 | 6.47 (6.46-6.48) | 0.925 / 0.694 / 0.250 | 0.921 / 0.686 / 0.225 |

Engine ms/query = engine clock from DB open to last TSV byte / 11,211 queries; process start, CUDA context and query
preparation (~9 s per 11,211 queries, CPU) are excluded and listed in `phase8/reps_gpu6/*.time.txt`.

## Middle stage at 0.5 M timed alone on GPU 6 (22:12, ours sum+CSLS, K1 = 10k, 300 TEST queries; `phase8/reps_gpu6`)

| Stage | engine time / query | note |
|---|---|---|
| SW over 10k candidates (int8, 41-42 GCUPS) | 25.6 ms kernel+stage 2 (38.7 ms incl. process start and I/O for two engine calls) | 2.97 G cells / query |
| 3D rescoring of the top 1000 (no gate, tm-fast1) | 15.5 ms | AFDB entries are longer than SCOPe's |
| Stage-1 scan | 0.17-0.19 ms at 5 M (phase 3), est. ~2 ms at 54 M | |

Recall equals the lane run (superfamily 0.418 / 0.597 / 0.737). Corrected estimate for 54 M: ~2 + 26 + 16 ≈ 44 ms/query
(the earlier ~31 ms assumed the 4 ms 3D cost of SCOPe-sized, gated lists).

## Middle stage at 5 M, per stage on GPU 6 alone (22:24-22:32, `jobs/p8_mid5M_gpu6.sh`, 300 TEST queries, ours sum+CSLS)

| Stage | time / query | note |
|---|---|---|
| Stage-1 scan, 5 M | 0.17-0.19 ms (phase 3); 55 M measured 1.4-1.7 ms | |
| SW over the vector top 10k (int8, 42 GCUPS) | 26.2 ms | 0.97 G cells / query |
| final 1000: SW + 3D (stage 2 + 3 compute) | 8.3 ms | engine-internal incl. DB open and TSV write: 18.8 ms |

Recall equals the lane run (superfamily @1000: plain 0.433, middle 0.484). Per-query stage costs do not depend on N
(they depend on K1 and entry length); only the scan grows with N.

## Foldseek at 5 M and Foldseek-GPU (measured 22:20-23:25; SCOPe superfamily recall@1000, TEST queries, wall s for 300 queries)

| Setting | 0.5 M | 5 M | 7.5 M |
|---|---|---|---|
| CPU -s 4 | 0.226 (4.8 s) | 0.123 (23.0 s) | 0.114 (27.1 s) |
| CPU default | 0.336 (11.2 s) | 0.166 (80.4 s) | 0.143 (109 s) |
| CPU max-seqs 10000 | 0.494 (24.2 s) | 0.230 (104 s) | 0.184 (132 s) |
| CPU max-seqs 100000 | 0.572 (96.2 s) | 0.251 (222 s) | 0.201 (288 s) |
| CPU exhaustive | 0.624 (820 s) | 0.270 (1,970 s) | 0.214 (2,721 s) |
| GPU default (foldseek-gpu da3e122) | 0.323 (6.9 s) | 0.155 (22.2 s) | |
| GPU max-seqs 10000 | 0.473 (24.5 s) | 0.224 (50.4 s) | |

CPU runs: 16 threads at machine load 35-110 (shared, not quiet; quiet repeats queued). GPU runs: GPU 6 with 16 CPU threads, at
machine load 72-90; wall times include DB loading. Ours at 5 M (same queries): plain 0.433, middle stage 0.484 (sum),
WCCN + RRF-normalised middle 0.491, label-free wtm 0.492; 0p plain 0.321, 0p + middle 0.406.

## Two truths, recall/precision versus time at 0.5 M and 5 M (measured 00:50; `phase8/curve_two_truths.py`, `curve/`)

Structure truth = 0p TM >= 0.5 from exhaustive runs only, no pipeline list contributes (0.5 M: 50k-deep dense run; 5 M:
the same plus nine chunked exhaustive runs over the other 4.5 M entries, ~51,300 truth targets per query, so recall@1000
is tiny and fixed-denominator precision is the informative metric). 300 TEST queries. Times in ms/query: ours from
measured stage times (scan, SW over K1, SW + 3D on the final 1000; GPU 6, the 20k SW on borrowed GPU 1); prefilter times
measured (CPU k-mer: 16 threads, machine load 110-127); Foldseek CPU 16 threads at load 35-130 (not quiet); Foldseek-GPU
wall incl. DB load on GPU 6. Union pipelines are summed sequentially.

| Pipeline | 0.5 M ms | P@100 | P@1000 | SCOPe sf R@1000 | 5 M ms | P@100 | P@1000 | SCOPe sf R@1000 |
|---|---|---|---|---|---|---|---|---|
| 0p K1000 | 8.3 | 0.478 | 0.102 | 0.492 | 8.5 | 0.705 | 0.250 | 0.321 |
| ours default (WCCN K1000) | 8.3 | 0.631 | 0.157 | 0.698 | 8.5 | 0.858 | 0.369 | 0.464 |
| ours + middle 10k | 34.5 | 0.722 | 0.246 | 0.744 | 34.7 | 0.901 | 0.538 | 0.473 |
| ours + middle 20k | 57.4 | 0.740 | 0.263 | 0.729 | | | | |
| ours + Foldseek-GPU candidates + middle 10k | 116 | 0.763 | 0.291 | 0.716 | 203 | 0.925 | 0.629 | 0.412 |
| ours + k-mer prefilter + middle 20k | 95 | **0.777** | 0.303 | 0.716 | 352 | **0.932** | 0.650 | 0.411 |
| Foldseek -s 4 | 16 | 0.483 | 0.128 | 0.226 | 77 | 0.707 | 0.369 | 0.123 |
| Foldseek default | 37 | 0.648 | 0.200 | 0.336 | 268 | 0.853 | 0.474 | 0.166 |
| Foldseek max-seqs 10000 | 81 | 0.697 | 0.292 | 0.495 | 346 | 0.885 | 0.617 | 0.229 |
| Foldseek exhaustive | 2,733 | 0.739 | **0.360** | 0.624 | 6,566 | 0.910 | **0.691** | 0.270 |
| Foldseek-GPU default | 23 | 0.636 | 0.195 | 0.323 | 74 | 0.842 | 0.466 | 0.155 |
| Foldseek-GPU max-seqs 10000 | 82 | 0.691 | 0.288 | 0.474 | 168 | 0.880 | 0.608 | 0.225 |

Where each wins (stated plainly):
- Up to ~60 ms/query ours wins on both truths: at 5 M ours + middle 10k (35 ms) has P@1000 0.538 vs 0.466 for Foldseek-GPU
  default (74 ms) and 0.474 for Foldseek CPU default (268 ms), and twice to three times the SCOPe recall.
- At equal time around 100-350 ms the union pipelines (our vectors + Foldseek's prefilter candidates, our middle stage)
  match or beat Foldseek max-seqs 10000 (5 M P@1000 0.650 vs 0.617 at ~350 ms; 0.629 vs 0.608 GPU vs GPU) and have the
  highest P@100 of all methods, including Foldseek exhaustive (0.932 vs 0.910).
- Deep in the list Foldseek exhaustive still leads (5 M P@1000 0.691 vs 0.650) at 19-190x our time. Not closed.
- SCOPe-label recall: ours leads at every size and time point.
Caveats: the CPU k-mer prefilter time (295 ms at 5 M) dominates our union pipeline and was taken on a loaded machine;
a GPU prefilter run (p1u_gpupref) is queued. Foldseek-CPU times are not quiet-machine times (repeat queued).

## End-to-end timed runs in the engine (measured 01:47-01:52, borrowed A40 GPU 0 of lane x0; `jobs/p8_e2e_engine.sh`)
Engine v7 adds `--rescore-topn N` (the middle stage inside one engine call: SW over all K1 candidates, 3D on the top N per
query by SW/sqrt(min L), top 1000 out). 0.5 M + SCOPe, 300 TEST queries, 2 repeats, machine load 66-81. Engine-internal
ms/query (SCOPe + AFDB part; DB open excluded, 0.7 s per run) and wall ms/query of the whole timed block:

| Pipeline | engine ms/query | wall ms/query (incl. DB open, python glue) | summed stage estimate |
|---|---|---|---|
| default (K1 1000, 3D 1000) | 13.1 | 19.3 | 8.3 |
| K1 3000, 3D 3000 | 28.5 | 33.1-36.5 | |
| middle 10k (3D 1000) | 43.8 | 46.9-50.7 | 34.5 |
| middle 10k, 3D on 3000 | 49.0 | 54.2-54.8 | 51.1 |
| GPU prefilter (10.1) + union 20k + 3D on 3000 | 101 + 10 = 111 | 289-291 | 84 |

Engine times are 1.0-1.6x the summed stage estimates (candidate-file parsing and per-call setup are inside the engine
time). The union wall time is dominated by python glue (reading the prefilter TSV, name lookups over the 7.5 M-entry index,
writing candidate files: ~50 s of 87 s); in a tool the prefilter hands candidates over in memory. The curve uses engine
times where measured; at 5 M / 7.5 M it adds the measured scan / prefilter at that N to the N-independent engine time.

## Foldseek timing repeats (measured 01:54-02:21, 16 threads, shared machine, load 73-97; `jobs/p8_fs_reps*.sh`)
ms/query, repeat 1 / repeat 2 (first runs used in the curve in brackets):

| | 0.5 M | 5 M | 7.5 M |
|---|---|---|---|
| Foldseek default | 44 / 45 (37) | 255 / 262 (268) | 422 / 379 (364) |
| Foldseek -s 9.5 --max-seqs 10000 -e 10 | 95 / 96 (81) | 378 / 358 (346) | 508 / 456 (439) |
| k-mer prefilter only (max-seqs 20000) | 32 / 31 (38) | 266 / 247 (295) | 386 / 401 |
| Foldseek-GPU default / ms10k (borrowed A40 GPU 3) | (23 / 82) | (74 / 168) | 98-99 / 208-218 |

Spread between repeats 2-11 %; between first runs and repeats up to 18 % at 0.5 M (load). The curve keeps the first runs;
ratios quoted in STORY carry this ~15 % uncertainty.

## End-to-end at 0.5 M, second and third sets (measured 01:59-02:33, borrowed A40 GPU 0; `jobs/p8_e2e_engine2.sh`, `p8_e2e_engine3.sh`)
| Pipeline | engine ms/query (excl. DB open) | wall ms/query (whole timed block) |
|---|---|---|
| fast (K1 500, 3D 500) | 9.8 | 16.8-17.4 |
| sensitive (K1 2000, 3D on top 1000 by SW/sqrt(min L)) | 18.3 | 26.0-26.4 |
| middle 10k, 3D on 5000 | 61.4 | 66.7-67.0 |
| GPU prefilter + union 20k, 3D on 5000 | 104.5 (+ 10.1 prefilter) | 333 |
| CPU k-mer prefilter (16 threads) + union 20k, 3D on 3000 / 5000 | 93.2 / 99.2 (+ ~32 prefilter) | 315-328 / 315-318 |

## The engine at 5 M is not N-independent (measured 02:24-02:36, `jobs/p8_e2e_engine5M.sh`)
GPU-prefilter union at 5 M, end to end: 542-547 ms/query wall; engine 250 / 271 ms/query (3D on 3k / 5k) against 93 / 105
at 0.5 M on the same number of candidates. Cause (timing json): the 5 M candidate DB (2.4 M entries, 15 GB) does not fit
the GPU next to the other buffers, so the engine streams candidate blocks from host memory (`residency_mode: streaming`,
103 GB host-to-device for 300 queries) and, because it has no target score bound for DBs above 32 M residues, falls back
from the int16 tensor-core SW kernel (42 GCUPS) to the v1 kernel (21 GCUPS). The curve's 5 M / 7.5 M times that took the
0.5 M engine time were therefore too low; they are now marked as estimates (lower bounds) until `p8_eng_scale*`
(engine v8 with `--bound-scan-max-res 0`, every curve pipeline at 5 M and 7.5 M) replaces them with measurements.
At 5 M the GPU-prefilter union with 3D on 3k / 5k reaches structure P@1000 0.705 / 0.710 (Foldseek exhaustive 0.691).

## Foldseek exhaustive repeats (measured 02:25-03:07, 16 threads, load 64-86; `jobs/p8_fs_exh_reps.sh`)
0.5 M: 781 / 785 ms/query (first run, 22:28 yesterday: 2,733 ms/query at load 47 on the fs_scale DB); 5 M: 6,792 ms/query
(first run 6,566). The 0.5 M first run is 3.5x slower than both repeats on the corrected DB (scratch/fsg_500000/m); cause not
established (the first run used the fs_scale subset DB built before the createsubdb header fix). **The curve now takes the
fastest of first run and repeats for every Foldseek CPU setting and for the k-mer prefilter** (favours the competitor), so
Foldseek exhaustive at 0.5 M is 781 ms/query, and ratios against it in STORY are recomputed.

## Engine at 5 M / 7.5 M measured, v7 vs v8 (02:38-03:30, borrowed A40 GPUs 0 / 1; `jobs/p8_eng_scale*.sh`)
Engine v8 (`--bound-scan-max-res 0`) gives byte-identical hit lists to v7 for every pipeline at both sizes (checked:
`phase8/eng_scale/*_agree.txt`, all pairs common, max score difference 0.000) and runs the int16 SW kernel. Engine
ms/query (excl. DB open; SW / 3D in brackets), v7 -> v8 (mean of 2 repeats):

| Pipeline | 5 M | 7.5 M |
|---|---|---|
| default K1000 | 31.1 -> 29.0 (SW 13.5 -> 6.7) | 31.3 -> 32.1 (13.1 -> 7.4) |
| middle 10k | 113 -> 81 (85 -> 50) | 122 -> 85 (92 -> 54) |
| middle 10k, 3D on 3k | 118 -> 101 | 139 -> 105 |
| GPU union 20k, 3D on 3k | 265 -> 188 (205 -> 128) | 273 -> 208 (216 -> 141) |
| GPU union 20k, 3D on 5k | 263 -> 200 (192 -> 124) | 268 -> 218 (199 -> 138) |

At scale the candidate DB is streamed from host memory (page cache of a disk-backed file), so the engine is 2-3x slower
than the resident 0.5 M case; the remainder of the gap after v8 is the host-side gather (about half of stage 2). The curve
now uses these measurements (+ measured scan and prefilter at that size). Pipeline times (ms/query) and structure P@1000:
5 M: default 29 (0.369), middle 10k 81 (0.538), GPU union + 3D 5k 250 (0.710) vs Foldseek default 255 (0.474), Foldseek-GPU
default 74 (0.466), Foldseek exhaustive 6,566 (0.691). 7.5 M: 32 (0.422), 85 (0.594), 289 (0.759) vs 364 (0.533), 99
(0.524), 9,071 (0.746). Fast / sensitive at 5 / 7.5 M are still 0.5 M-engine estimates (being measured).

## Why the engine streams at 5 M (03:57, engine v9 `ZP_DEBUG_PLAN`, `jobs/p8_plan_debug.sh`)
At 0.5 M the VRAM plan is: free 47.4 GB, fixed buffers 0.55 GB, tier-0 0.51 GB, target residues 9.95 GB (155 M residues x
64 B packed) -> resident. The 5 M union candidate DB holds 2.42 M distinct entries (all queries' candidates together),
i.e. ~750 M residues x (64 B packed + 12 B coordinates) ~ 57 GB > 47 GB, so streaming is intrinsic to batching 300 queries
over a candidate set this size; the 5 M part of the debug job was cancelled (no information left to gain; it would have
held an expansion slot). Next engineering step: gather per query batch from a RAM-resident (not page-cache) store, or
smaller per-batch candidate unions, rather than residency.

## Streaming cost and multithreaded gather (measured 04:06-04:13, borrowed GPU 3; `jobs/p8_gather_mt.sh`, engine v10)
0.5 M DB on the RAM disk, GPU-prefilter union 20k + 3D on 5k, AFDB part, streaming forced with --max-block-bytes. All
lists identical to the resident run (checked per run). Engine ms/query (stage 2 / SW kernel / 3D):

| Mode | total | stage 2 | SW kernel | 3D |
|---|---|---|---|---|
| resident (v10) | 92.1 | 57.3 | 52.6 | 25.6 |
| streaming, v8 (1 gather thread) | 129.8 | 77.3 | 52.7 | 42.2 |
| streaming, v10 --gather-threads 4 / 8 | 130.6 / 122.7 | 77.5 / 73.3 | 52.9 / 52.7 | 41.9 / 39.0 |

Streaming adds ~38 ms/query at this size: ~20 ms host gather + pack in stage 2 and ~17 ms in the 3D stage (coordinates are
gathered too, single-threaded). Eight gather threads recover ~4 ms of stage 2 (and ~3 ms in 3D through less contention):
a small gain from a RAM-resident DB; the 5 M run (`p8_eng_scale3_5M`, disk-backed page cache) tests the larger case. The
3D-stage coordinate gather is the next target.
v11 (coordinate gather of the 3D stage threaded too; 04:16-04:20, `jobs/p8_gather_mt2.sh`): streaming 128.8 / 129.1 / 130.3
ms/query with 1 / 8 / 16 threads (resident 93.3); lists identical. **Negative result:** on a RAM-resident DB the streaming
penalty is not host memcpy; it is the serial gather -> pack -> SW / 3D sequence per chunk (no overlap of the next chunk's
gather and upload with the current chunk's kernels) and the repacking of the 3D stage's targets. Next: double-buffer chunks
across stage-2 / 3D calls and reuse the stage-2 pack for the 3D stage.

## Engine end to end at 0.5 M on three borrowed A40s (GPU 0 / 3 / 2; `jobs/p8_e2e_engine*.sh`, `p8_e2e_rep*.sh`)
Engine ms/query (excl. DB open), two repeats each:

| Pipeline | GPU 0 | GPU 3 | GPU 2 |
|---|---|---|---|
| fast K500 | 9.8 / 9.9 | 10.2 / 9.7 | 9.8 / 9.6 |
| default K1000 | 13.3 / 13.0 | 13.6 / 13.0 | 13.2 / 13.2 |
| sensitive K2000 | 18.6 / 18.1 | 17.0 / 17.5 | 16.4 / 17.1 |
| middle 10k | 43.8 / 40.1 | 41.8 / 41.9 | 39.1 / 42.4 |
| middle 10k, 3D 3k | 48.5 / 48.8 | 50.6 / 50.4 | 48.5 / 48.2 |
| middle 10k, 3D 5k | 60.3 / 59.4 | 60.0 / 61.0 | 57.9 / 56.9 |
| GPU union 20k, 3D 3k | 99.0 / 92.6 | 91.9 / 98.9 | 95.1 / 94.9 |
| GPU union 20k, 3D 5k | 104.5 / 107.4 | 104.1 / 102.2 | 97.9 / 106.1 |

Spread across GPUs and repeats <= 10 %. These are on a machine with load ~75 and other users on GPUs 4-7; the quiet GPU 6/7
timings asked for by the protocol are still to be taken when the STOP on lane `zerop` is lifted.

## v10 multithreaded gather at 5 M (disk-backed candidate DB; `jobs/p8_eng_scale3.sh`, 8 threads)
Engine ms/query v8 -> v10: union 20k 3D 5k 200 -> 189, middle 10k 81 -> 76, default 29 -> 26 (lists unchanged). A 5-10 %
gain on the page-cache-backed DB (none on the RAM disk), consistent with the serial gather -> kernel structure being the
main cost.

Fourth A40 (GPU 1, `jobs/p8_e2e_rep3.sh`, 04:55-05:04): fast 9.8 / 9.3, default 12.8 / 12.7, sensitive 16.7 / 17.0, middle 10k
40.0 / 40.2, middle 3D 3k 51.9 / 49.5, 3D 5k 61.5 / 59.3, GPU union 3D 3k 91.2 / 91.1, 3D 5k 99.5 / 98.8 ms/query. Over four
GPUs x two repeats the GPU-union 3D-5k pipeline runs 97.9-107.4 ms (mean 103.8) in the engine.

## Tool modes at 7.5 M (`jobs/p8_eng_scale2_75.sh`, v8, streamed; 04:08-05:01)
Engine ms/query (two repeats): fast K500 22.4 / 21.6, sensitive K2000 38.5 / 37.0, union WCCN 5k + GPU prefilter 10k with 3D
on 5k 178.8 / 193.8 (20k union 230.8 / 204.9 in this run, 218 earlier; default 32.0 / 32.2). Lists identical to v7.

## v10 (8 gather threads) at 7.5 M (`jobs/p8_eng_scale3_75.sh`, 05:00-05:29)
Engine ms/query v8 -> v10: GPU union 20k 3D 5k 218 -> 195 (204.0 / 186.3), middle 10k 85 -> 77, default 32 -> 28. Curve at
7.5 M with v10: union 3D 5k 267 ms per query end to end (scan + prefilter + engine, each measured at 7.5 M) vs Foldseek
exhaustive 9,071 ms (1/34).

## FINAL engine timings at 0.5 M on GPU 6 (lane zerop, 05:32-05:40, `jobs/p8_e2e_gpu6.sh`; load average ~33, GPUs otherwise idle)
Engine ms/query excl. DB open (2 repeats): fast K500 10.0 / 9.3, default 13.3 / 12.9, sensitive K2000 16.8 / 16.8, middle 10k
40.4 / 39.5, middle 3D 3k 50.1 / 48.3, middle 3D 5k 57.8 / 57.5, GPU union 3D 3k 89.6 / 89.5, GPU union 3D 5k 99.2 / 98.7.
Within the spread of the four borrowed A40s. The curve (Table 12) now takes 0.5 M engine times from this run; end to end
GPU union 3D 5k = 109 ms per query (scan + Foldseek-GPU prefilter + engine) vs Foldseek exhaustive 781 ms (1/7).
Queued on GPU 6: v10 at 5 M and 7.5 M (all eight pipelines), Foldseek-GPU 7.5 M timing.

## FINAL engine timings at 5 M / 7.5 M on GPU 6 (v10, 8 gather threads; `jobs/p8_eng_scale_gpu6_*.sh`, 05:40-06:35)
ms/query, 2 repeats, 5 M | 7.5 M: fast 18.3 / 18.4 | 20.2 / 20.1; default 26.9 / 27.0 | 28.4 / 28.4; sensitive 32.7 / 32.6 |
34.2 / 34.2; middle 10k 78.1 / 78.0 | 76.8 / 76.2; middle 3D 3k 94.2 / 93.9 | 93.7 / 96.1; union 15k 3D 5k 176.1 / 172.3 |
176.9 / 176.3; GPU union 20k 3D 3k 179.7 / 180.4 | 184.3 / 178.7; 3D 5k 187.4 / 182.2 | 202.4 / 203.1.
Foldseek-GPU at 7.5 M on GPU 6 (`p8_fsgpu75M_gpu6`): default 94.0 / 94.4, --max-seqs 10000 175.4 / 175.2 ms/query.
The curve now takes all engine and Foldseek-GPU 7.5 M times from GPU 6. Still from borrowed A40s: the Foldseek-GPU ungapped
prefilter of the union (10 ms at 0.5 M) and the vector scan.
GPU 6 Foldseek-GPU ungapped prefilter (max-seqs 20000; `jobs/p8_gpref_gpu6.sh`, 3 repeats): 9.0-9.4 / 48.4-49.7 / 71.1-71.6
ms/query at 0.5 / 5 / 7.5 M. Curve (all components but the vector scan now on GPU 6): GPU union 3D 5k 108 / 234 / 274 ms.
