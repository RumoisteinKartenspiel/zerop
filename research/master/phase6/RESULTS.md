# Phase 6: calibration (status: first version done, gate met on held-out data; 2026-12-15 18:20)

Model (`calib2.py`): z = score / sqrt(min(Lq, Lt)) for rescored pairs (score > 0); P(TP | z) by isotonic regression
fitted on SCOPe40 **DEV-fold** queries, pooled hits of the engine (K = 1000, Stage 1 t0 + 0.5 z3 − 0.5 r_t, gate 35,
tm-fast1). TP = same superfamily (CATH: same H), FP = different fold (CATH: different T), others ignored.
The reported FDR above a threshold is the mean of 1 − P over the hits above it. Model table: `calib2_k1000_sxcs_model.npz`.

| data (never used for fitting except DEV) | claimed 1 % | claimed 5 % | claimed 10 % |
|---|---|---|---|
| SCOPe40 DEV (fit) | 1.02 % (26,598 TP) | 5.02 % | 10.04 % |
| SCOPe40 TEST | 0.87 % (93,256 TP) | 4.33 % (140,427) | 8.27 % (159,924) |
| CATH S40 q1000 | 1.01 % (18,124 TP) | 4.22 % (32,168) | 6.93 % (38,245) |

Observed/claimed ratio 0.69–1.01 everywhere: **gate (within a factor 1.5) met**; the model is conservative at 10 %.
Pooled score choice: z (length-normalised) finds more TPs at every FDR than the raw score (SCOPe TEST at 1 %:
93k vs 55k TP; `calib.py`). Open: refit for the final frozen settings; E-value-style output column in the TSV.

Same procedure for the fast (K = 500) and sensitive (K = 2000) lists (each refitted on its own DEV hits; measured 18:55):

| mode | SCOPe TEST observed at 1 / 5 / 10 % | CATH q1000 observed at 1 / 5 / 10 % |
|---|---|---|
| K 500 | 0.88 / 4.62 / 8.93 % | 0.98 / 4.32 / 7.14 % |
| K 1000 | 0.87 / 4.33 / 8.27 % | 1.01 / 4.22 / 6.93 % |
| K 2000 | 0.89 / 4.22 / 8.02 % | 1.04 / 4.28 / 6.99 % |

All within the factor-1.5 gate. The tool currently ships the K = 1000 model for every mode; applying it unchanged to the K = 500 / 2000 lists is not yet tested (open).

## Refit for the final frozen modes (WCCN Stage 1; measured 2026-12-16 ~01:00, `jobs/p6_calib_final.sh`, `calib2.py`)
Isotonic P(TP | z) fitted on SCOPe40 DEV-fold queries for each tool mode, checked on SCOPe40 TEST folds and CATH S40
(q1000; TP = same H, FP = different T), which the fit never sees. Observed FDR (TP count) at the thresholds where the model
claims 1 / 5 / 10 %:

| mode | set | claimed 1 % / 5 % / 10 % |
|---|---|---|
| fast | DEV (fit) | 0.010 (22,537) / 0.050 (40,881) / 0.100 (48,407) |
| fast | SCOPe TEST | 0.009 (80,918) / 0.051 (133,826) / 0.099 (153,640) |
| fast | CATH | 0.011 (15,552) / 0.052 (29,717) / 0.086 (35,743) |
| default | DEV (fit) | 0.010 (22,545) / 0.050 (40,422) / 0.100 (47,482) |
| default | SCOPe TEST | 0.009 (81,103) / 0.048 (133,990) / 0.092 (153,919) |
| default | CATH | 0.011 (15,624) / 0.052 (30,466) / 0.084 (36,922) |
| sensitive | DEV (fit) | 0.010 (22,548) / 0.050 (40,300) / 0.100 (47,172) |
| sensitive | SCOPe TEST | 0.009 (81,155) / 0.047 (134,214) / 0.089 (154,305) |
| sensitive | CATH | 0.012 (15,638) / 0.053 (30,840) / 0.084 (37,619) |

Gate (observed within ±20 % of claimed on held-out data) met for every mode and level: ratios 0.84-1.20 (worst: CATH at
10 %, conservative 0.84; CATH at 1 % 1.2x). Models: `phase6/calib3_wccn_{mode}_model.npz` (work directory).
