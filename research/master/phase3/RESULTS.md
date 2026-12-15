# Phase 3: native Stage 1 (status: partly done, 2026-12-15 18:05)

Stage 1 of the frontier engine (`cpp/zerop_fe_gpu.cu`, binary `bin_fe/zerop_fe_gpu_v3`):

    s1(q, t) = cos(t0_q, t0_t) + w · cos(z3_q, z3_t) − a · r_t

- t0: 0p's 512-D zero-parameter vector (unchanged, from the DB).
- z3: 256-D int8 3Di k-mer vector (smoothed 3-mer counts with Foldseek's 3Di substitution matrix, sqrt, L2,
  SVD-256 basis + int8 scale **fitted on SCOPe40 DEV-fold domains only**; `phase1/vecs.py`, C++ port
  `cpp/zerop_z3.cpp`). In the engine: an extra fp16 GEMM block (`--s1-extra T.f16 Q.f16`, weight folded into T).
- r_t: hubness (CSLS) term, mean similarity of target t to its k = 50 nearest database entries in the s1 space,
  computed once per database at build time (`--s1-bias rt.f32 --s1-bias-w a`; 4 B/entry, could be 2 B).
- Cost: Stage 1 = 0.06 s GEMM + 0.10 s selection for 11,211 queries × 11,211 targets.

## Results (A40, SCOPe40 all 11,211 queries, harness metric; query vectors precomputed; gate T = 35, tm-fast1)
| Stage 1 | K | ms/q | ROC5 fam/sf/fold |
|---|---|---|---|
| t0 (0p) | 1000 | 4.8 | 0.887/0.621/0.204 |
| t0 − 0.5 r_t | 1000 | 4.4 | 0.903/0.644/0.220 |
| t0 + 0.5 z3 | 1000 | 4.4 | 0.909/0.664/0.234 |
| t0 + 0.5 z3 − 0.5 r_t | 300 | 2.0 | 0.898/0.634/0.225 |
| t0 + 0.5 z3 − 0.5 r_t | 500 | 2.7 | 0.908/0.657/0.234 |
| t0 + 0.5 z3 − 0.5 r_t | 1000 | 4.1 | 0.917/0.679/0.240 |
| t0 + 0.5 z3 − 0.5 r_t | 2000 | 6.8 | 0.922/0.689/0.240 |
| t0 + 0.5 z3 − 0.5 r_t | 3000 | 9.1 | 0.923/0.691/0.239 |
| 0p exhaustive (reference) | all | 62 | 0.923/0.690/0.235 |

Engine output equals the `--cands-tsv` emulation (0.910/0.665/0.234 both for t0 + 0.5 z3 at K = 1000, no gate):
**emulation gate (within 0.002) met.** CSLS a ∈ {0.25, 0.5, 1.0}: 0.5 best; k 50 vs 200 equal (chosen on all
queries so far — DEV/TEST split metrics pending).

## Held-out CATH S40 (q1000, nothing tuned on CATH) — see PROGRESS 18:00
K = 1000: 5.0 ms/q, H/T 0.708/0.147 (+0.055 / +0.026 vs 0p default, CIs exclude 0); K = 2000: 7.4 ms/q,
0.724/0.150, equal to 0p exhaustive (140 ms/q) within CIs.

## Open
- Scan time at 5 M entries / 54 M extrapolation (job p3_s1_scan_timing queued); sign-code variant in the engine
  (phase 1 decides whether codes are needed: ≤128 B/entry).
- Index build tool with shipped tables (z3 model `phase1/z3model_dev.npz` / `.bin`; r_t computed per database).

## TEST folds (7,814 queries; measured, `bin/zfast.py` = `zeval.py` values; CIs for K500-2000 in phase 2 / paper Table 1b)

| run | ms/query (all queries, vectors precomputed) | TEST ROC5 | DEV ROC5 |
|---|---|---|---|
| 0p stock K1000 | 9.8 | 0.883/0.618/0.180 | 0.899/0.632/0.261 |
| 0p exhaustive | 62 | 0.919/0.681/0.209 | 0.932/0.712/0.297 |
| ours K500 sx+CSLS | 2.7 | 0.904/0.652/0.212 | 0.919/0.672/0.287 |
| ours K1000 sx+CSLS | 4.1 | 0.914/0.673/0.216 | — |
| ours K2000 sx+CSLS | 6.8 | 0.919/0.681/0.215 | 0.930/0.712/0.298 |
| ours K3000 sx+CSLS | 9.1 | 0.920/0.682/0.214 | — |

At the cost of stock 0p (9.8 ms), ours reaches the exhaustive 0p accuracy on TEST (K2000-3000); fold ROC5 saturates
at about K1000. CSLS a = 0.5 and k = 50 were first chosen on all queries. DEV-only check (K1000, measured 2026-12-15):

| CSLS a (k) | DEV ROC5 | TEST ROC5 |
|---|---|---|
| 0 | 0.917/0.677/0.292 | 0.906/0.659/0.210 |
| 0.25 (50) | 0.923/0.688/0.294 | 0.912/0.669/0.213 |
| 0.5 (50) | 0.925/0.696/0.296 | 0.914/0.673/0.216 |
| 1.0 (50) | 0.927/0.700/0.292 | 0.911/0.668/0.213 |
| 0.5 (200) | 0.925/0.696/0.296 | 0.914/0.674/0.217 |

On DEV, a = 0.5 and 1.0 tie (mean of the three levels 0.639 vs 0.640; 1.0 better on family/superfamily, 0.5 on fold);
we keep 0.5 (frozen), k = 50 (k = 200 identical). TEST was not used for the choice.

## Stage-1 scan at 55 M entries, measured (2026-12-15 22:20, A40 GPU 6 alone; `phase3/s1_scan_54M.py`, `jobs/p3_scan54M.sh`)

The 5 M AFDB sample vectors replicated 11x (55 M entries; scan time does not depend on content), exact scores +
threshold top-1000 selection, best of 3 (fp16 streaming: best of 2); query-side vectors excluded.

| Representation | where | ms / query, B = 512 | B = 2048 |
|---|---|---|---|
| 512-bit sign codes (64 B/entry, 3.5 GB) | device | 1.69 | 1.65 |
| 128-D vectors (stand-in for the 128 B int8 PCA code, 13.8 GB fp16) | device | 1.44 | 1.48 |
| full 768-D fp16 (1,536 B/entry, 83 GB) | host RAM, streamed in 2 M chunks (pinned double buffer) | 10.2 | 3.33 |

This replaces the earlier linear extrapolation (~1.6-1.9 ms from 5 M): at AFDB50 size the compact codes scan in
~1.5-1.7 ms per query on one A40, and even the full vectors, which do not fit the card, cost 3.3 ms per query with
batches of 2048 queries.
