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
