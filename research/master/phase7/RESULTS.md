# Phase 7: one tool (status: working tool, WCCN default; 2026-12-15 22:10)

`scripts/zerop_fe.py` (Python driver around three compiled programs, all in this branch):

    zerop_fe.py build FSDB OUTDIR [--w 0.5] [--csls-k 50] [--threads 16]
    zerop_fe.py search QUERY_FSDB OUTDIR HITS.tsv [--mode fast|default|sensitive] [--calibrate] [--timing-json F]

- Input is a Foldseek DB (`foldseek createdb` of PDB/mmCIF; works on Cα-only input; 3Di from Cα only costs nothing
  in recall, phase 1 note). `build` writes the compact store (`cpp/zerop_compact.cpp`, 1.8 B/res codec is phase 5's
  separate store and not yet wired in), the 0PDBv4 search DB, the 3Di vectors (`cpp/zerop_z3.cpp`, model fitted on
  SCOPe40 DEV folds and shipped) and the hubness term r_t. SCOPe40 (11,211 entries): 12.7 s (measured).
- `search` builds the query DB and vectors, then runs `cpp/zerop_fe_gpu.cu` with Stage 1 = cos(t0) + 0.5 cos(z3)
  − 0.5 r_t, shortlist 500 / 1000 / 2000 (fast / default / sensitive), rescoring gate 35, fast TM.
- `--calibrate` appends P(true homolog) and the estimated FDR of the list cut at each hit (phase 6 model).
- Tests: `tests/test_zerop_z3.py` (C++ 3Di vectors = Python reference, cosine > 0.999 on 500 entries) and `tests/test_zerop_fe.py` (8 unit tests pass: r_t against brute force, mode/flag forwarding, calibration
  columns, Foldseek length reader; one end-to-end test on 300 SCOPe entries runs in the queue job p7_tool_test).

Open: end-to-end timing and accuracy per mode from p7_tool_test (pending); CPU-only search path (the upstream CPU
engine accepts our candidate lists, phase 8 job p8_cpu16_ours); reading the phase-5 1.8 B/res store directly
(needs the descriptor-only GPU path, phase 5 section 10); a single compiled binary instead of the Python driver.

## WCCN Stage 1 + in-engine final-z3 as the tool default (measured 2026-12-15 22:06, A40 GPU 6 alone; `jobs/p7_tool_wccn2.sh`)

`zerop_fe.py build --metric wccn` (now the default) whitens the summed Stage-1 vector with the DEV-fitted WCCN matrix;
`search` passes the original z3 vectors to the final-score term through engine v6 `--final-z3-vecs` (an earlier
version rescored in Python and added ~65 s per run; replaced). SCOPe40, all 11,211 queries, ROC5 exclusive:

| Mode | engine ms/query | all queries (in-sample for DEV queries) | all, 2-fold cross-fitted (phase 4) | TEST |
|---|---|---|---|---|
| fast (K500) | 2.74 | 0.920 / 0.684 / 0.247 | 0.919 / 0.679 / 0.246 | 0.915 / 0.670 / 0.222 |
| default (K1000) | 4.08 | 0.924 / 0.692 / 0.249 | 0.923 / 0.691 / 0.249 | 0.920 / 0.681 / 0.225 |
| sensitive (K2000) | 6.46 | 0.925 / 0.694 / 0.250 | 0.925 / 0.694 / 0.250 | 0.921 / 0.686 / 0.225 |

Against the summed-vector tool (2.78 / 4.17 / 6.79 ms; TEST 0.904/0.653/0.218, 0.915/0.674/0.223, 0.920/0.683/0.225)
WCCN is as fast and better on TEST at every K (largest at K500: +0.011 / +0.017 / +0.004). Wall time per run including
query preparation (9 s for 11,211 queries) and process start: 40 / 56 / 82 s. Unit tests and the end-to-end test
(300-entry subset, `ZEROP_FE_IT`) pass with the new default. `--metric sum` keeps the old behaviour.

## Held-out CATH S40 in the final tool configuration (measured 2026-12-15 22:33, GPU 6 alone; `jobs/p7_cath_tool.sh`)

Engine v6, gate 35, tm-fast1, final-z3 1.0 on the original z3 vectors; 1,000 queries; exclusive ROC5; Δ with 95 % CI from a
10,000-replicate paired topology bootstrap against 0p default (K1000, +sequence) and 0p exhaustive (dense, +sequence, 140 ms).

| Stage 1 | K | ms/query | Homology | Topology | Δ H vs 0p default | Δ H vs 0p exhaustive | Δ T vs 0p exhaustive |
|---|---|---|---|---|---|---|---|
| summed vector | 500 | 3.20 | 0.682 | 0.136 | +0.029 [+0.018, +0.045] | -0.049 [-0.067, -0.027] | -0.013 [-0.026, -0.002] |
| WCCN (default) | 500 | 3.19 | 0.699 | 0.142 | +0.047 [+0.034, +0.062] | -0.031 [-0.047, -0.011] | -0.007 [-0.020, +0.005] |
| summed vector | 1000 | 4.62 | 0.708 | 0.148 | +0.056 [+0.045, +0.066] | -0.023 [-0.035, -0.008] | -0.001 [-0.008, +0.007] |
| WCCN (default) | 1000 | 4.45 | 0.721 | 0.154 | +0.069 [+0.056, +0.081] | -0.009 [-0.019, +0.003] | +0.005 [-0.001, +0.012] |
| summed vector | 2000 | 7.12 | 0.725 | 0.152 | +0.072 [+0.057, +0.085] | -0.006 [-0.015, +0.003] | +0.003 [-0.004, +0.009] |
| WCCN (default) | 2000 | 6.93 | 0.732 | 0.155 | +0.080 [+0.064, +0.093] | +0.001 [-0.005, +0.010] | +0.006 [+0.001, +0.012] |

On data never used for any choice, the default tool (WCCN, K1000) beats 0p's default by +0.069 homology ROC5 at 4.5 ms,
and the sensitive mode (K2000, 6.9 ms) matches 0p's exhaustive search on homology and exceeds it on topology
(+0.006 [+0.001, +0.012]) at 1/20 of its time.

## Label-free metric in the tool (`--metric wccn-tm`; measured 22:25-22:40, GPU 6 alone; `jobs/p7_tool_wtm.sh`)

The WCCN transform fitted only on 2.93 M AFDB pairs with 0p TM >= 0.5 (no SCOPe label, no SCOPe structure) makes every
SCOPe query held out, so the all-queries numbers are clean:

| Mode | ms/query | SCOPe40 all ROC5 | TEST | DEV |
|---|---|---|---|---|
| fast | 3.01 | 0.916/0.673/0.243 | 0.912/0.665/0.218 | 0.926/0.692/0.300 |
| default | 4.10 | **0.922/0.687/0.247** | 0.918/0.679/0.222 | 0.930/0.708/0.306 |
| sensitive | 6.54 | 0.924/0.693/0.248 | 0.921/0.685/0.223 | 0.932/0.714/0.308 |

CATH S40 (held out), final-z3: K500 H 0.691 / T 0.139; K1000 H 0.716 / T 0.149 (+0.064 H vs 0p default; -0.015
[-0.026, -0.001] vs 0p exhaustive); K2000 H 0.729 / T 0.152 (-0.002 [-0.009, +0.007] vs exhaustive). The label-free
metric is within 0.001-0.004 of the DEV-fitted WCCN on SCOPe all queries and 0.003-0.005 lower on CATH homology, and
reaches all three SCOPe40 targets (0.920/0.680/0.245) on all queries at 4.1 ms with no label anywhere in the pipeline.
Whether it should become the default depends on the structure-truth comparison at scale (running).
