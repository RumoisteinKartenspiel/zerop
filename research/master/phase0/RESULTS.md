# Phase 0: baselines, benchmark sets, split (status: partly done, 2026-12-15 14:50)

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

## Pending (queued)
- Exhaustive (dense) runs = paper headline reproduction; Foldseek d609cff on SCOPe40 (default / exhaustive / -e inf,
  3Di and 3Di+AA, 16 threads); split evaluations with bootstrap CIs of every record (11,202 set, all/dev/test).
- Paper Table 1 SCOPe rows.
