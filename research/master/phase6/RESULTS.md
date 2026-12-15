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
