# zerop GPU baseline on SCOPe40 (frontier next question 1)

> Archive note: copied from the gpu-m1 test bed (`$TESTBED` = `~/frontier_testbed`). Paths `exp/gpu/...` below refer to the test bed;
> here the run records are in `runs/` and the runner scripts in `scripts/`. Hit TSVs (4.2 GB) are not included.

Run 2026-12-15 on gpu-m1, physical GPU 6 (NVIDIA A40, 46 GB, driver 580, nvcc 12.0, sm_86), otherwise idle card.
Test bed rebuilt from scratch in `~/frontier_testbed` (zerop `compact-store`, code = c85cedc; SCOPe40 from
Foldseek's `scop40pdb.tar.gz`, 11,211 domains, 1,949,312 residues). Engine: stock `sw_fast_0p_gpu`
(`exp/gpu/bin`), profiling build `sw_fast_0p_gpu_prof` (adds `--cands-tsv` and stage-3 timers).
Benchmark flags as in `harness/frontier.py`. Runner: `exp/gpu/run.py`, queue: `exp/gpu/gpu_queue.sh sub prof all k`.
Every timed configuration ran 3 times; spread was under 1.5 %, the median is shown. Raw records: `exp/gpu/runs/*.json`.

Test bed check: stock CPU engine on the 2,000-query subset (6 threads) gives 0.899 / 0.640 / 0.215,
sens 0.151 / 0.412 / 0.476, identical to the 2026-12-14 baseline, in 74 s.

## 1. Shortlist size against time and accuracy (2,000-query subset, all 11,211 targets)

| Stage-1 shortlist | rescore3d | wall s | ms/query | stage 2 s | stage 3 s | ROC5 fam / sf / fold | sens@FDR 1/5/10 % | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| 300 | yes | 8.4 | 4.2 | 1.9 | 5.1 | 0.852 / 0.557 / 0.181 | 0.157 / 0.377 / 0.427 | 1,222 |
| 1000 (stock) | yes | 20.5 | 10.2 | 5.0 | 13.4 | 0.899 / 0.640 / 0.215 | 0.151 / 0.412 / 0.476 | 2,554 |
| 2000 | yes | 35.8 | 17.9 | 9.0 | 24.5 | 0.920 / 0.672 / 0.231 | 0.150 / 0.420 / 0.488 | 2,746 |
| 5000 | yes | 74.3 | 37.1 | 19.8 | 51.3 | 0.931 / 0.698 / 0.243 | 0.150 / 0.424 / 0.495 | 2,802 |
| none (`--dense`, all pairs) | yes | 127.1 | 63.5 | 38.2 | 84.1 | 0.932 / 0.703 / 0.244 | 0.150 / 0.424 / 0.495 | 2,838 |
| 300 | no | 3.6 | 1.8 | 1.9 | – | 0.842 / 0.534 / 0.158 | 0.087 / 0.250 / 0.316 | 584 |
| 1000 | no | 6.6 | 3.3 | 5.0 | – | 0.881 / 0.596 / 0.180 | 0.086 / 0.263 / 0.336 | 594 |
| 2000 | no | 11.1 | 5.5 | 9.2 | – | 0.898 / 0.620 / 0.190 | 0.086 / 0.265 / 0.341 | 604 |
| 5000 | no | 22.4 | 11.2 | 19.8 | – | 0.905 / 0.638 / 0.194 | 0.086 / 0.266 / 0.342 | 646 |
| none | no | 41.8 | 20.9 | 38.9 | – | 0.907 / 0.640 / 0.195 | 0.086 / 0.267 / 0.343 | 648 |
| 1000, `--tm-fast1` | yes | 16.4 | 8.2 | 5.1 | 9.2 | 0.899 / 0.640 / 0.215 | 0.151 / 0.412 / 0.476 | 2,554 |

GPU accuracy equals the CPU engine at every point that was run on both (K=300/1000/2000/dense from the 12-14 notes).

## 2. All 11,211 queries

| Mode | wall s | ms/query | stage 2 s | stage 3 s | ROC5 fam / sf / fold | sens@FDR 1/5/10 % |
|---|---|---|---|---|---|---|
| K=1000, rescore3d | 110.2 | 9.8 | 27.8 | 74.6 | 0.887 / 0.622 / 0.204 | 0.221 / 0.394 / 0.452 |
| K=1000, no rescoring | 32.0 | 2.9 | 27.3 | – | 0.868 / 0.580 / 0.169 | 0.095 / 0.264 / 0.327 |

The compact-bench README reports 51.1 s for the same search on an RTX 6000 Ada; the A40 takes 2.2× as long.

## 3. Where the time goes (profiling build, K=1000, rescore3d)

| Part | subset s | all s | share of total |
|---|---|---|---|
| Stage 1 (cosine top-k) | 0.06 | 0.19 | <1 % |
| Stage 2 (score-only SW, 41.8 GCUPS) | 5.0 | 27.8 | 25 % |
| Stage 3: SW again with traceback | 5.2 | 28.4 | 26 % |
| Stage 3: traceback | 0.14 | 0.8 | 1 % |
| Stage 3: lDDT + TM metrics | 7.9 | 43.8 | 40 % |
| TSV write | 1.0 | 5.6 | 5 % |

Rescoring is two thirds of GPU time, and half of that is recomputing an alignment stage 2 already computed.

## 4. Answers to question 1

- **Scaling with shortlist:** time is linear in the number of pairs (stage 2 at a constant ~41 GCUPS, stage 3 per pair constant).
  Alignments are not cheap enough on GPU to make large shortlists free: K=5000 recovers almost all of the gap to
  no prefilter (0.931 / 0.698 / 0.243 against 0.932 / 0.703 / 0.244) at 3.6× the cost of K=1000.
  Caveat from the plan stands: on SCOPe40, K=5000 is 45 % of the database.
- **`--cands-tsv`:** not in the stock GPU engine. The patched build (`exp/gpu/src/patch_cands.py`) works:
  feeding the stock top-1000 lists back reproduces the stock result exactly (0.899 / 0.640 / 0.215, 20.8 s).
- **Gate (`--gate-mode`):** not in the GPU engine at all (CPU only). With the CPU finding that 75 % of pairs can skip
  rescoring without loss, porting it would remove about 75 % of stage 3: an estimated 20.5 → about 10 s on the subset.
  Not measured.
- **`--rescore3d`:** supported; `--tm-fast1` cuts stage 3 by 31 % with identical metrics on this benchmark.
- **`zerop_compact --gpu` featuriser:** `feat-set` on all of SCOPe40: 1.12 s compute (1.74 M residues/s) on the A40,
  2.2–2.3 s wall; CPU with 32 threads 0.93 s compute (2.10 M residues/s), 1.6–1.7 s wall. Both bit-identical to the
  Python reference `set.feat.bin`. Both are above the 1.5 M residues/s target of plan question 4; the GPU path is not
  faster than 32 CPU threads on this machine.

## 5. What this suggests next

1. Port the rescoring gate to the GPU engine (largest single saving).
2. Keep the stage-2 alignment (or its end cell and band) so stage 3 does not recompute the SW: up to a further 26 %.
3. With 1 and 2, K=2000 should cost about what K=1000 costs today, for +0.02 / +0.03 / +0.016 ROC5. Measure.
4. Recall at AFDB scale is still the open risk; nothing here addresses it.
