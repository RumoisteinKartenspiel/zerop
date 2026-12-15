# Phase 4: buying back accuracy (status: in progress, 2026-12-15 18:25)

All selection on DEV folds, reported on TEST folds (11,202 set, exclusive ROC5 fam/sf/fold; `bin/zfast.py`).
Base: engine v3, Stage 1 = t0 + 0.5 z3 − 0.5 r_t, gate 35, tm-fast1.

## Final-score variants (offline on the K = 2000 hit list; `phase4/cosmix.py` and inline sweeps)
| final score for rescored pairs | DEV | TEST |
|---|---|---|
| 0p: s = SW · sqrt(lDDT · TM) | 0.930/0.712/0.298 | 0.919/0.681/0.215 |
| s / min(L)^0.15, ^0.3 | 0.929/0.708/0.297, 0.928/0.701/0.293 | — |
| SW · TM, SW · lDDT, log SW + 3 TM | all worse on DEV | — |
| log s + 1 · cos(t0) | 0.930/0.710/0.299 | — |
| **log s + 0.5 · cos(z3)** (chosen on DEV) | 0.930/0.712/0.306 | **0.920/0.683/0.225** |
| log s + 0.7 · cos(z3) | 0.930/0.710/0.306 | 0.920/0.683/0.227 |
→ the 3Di-vector cosine adds fold-level signal that SW, lDDT and TM do not carry (+0.009 fold on TEST, other
levels unchanged). In the engine as `--final-z3 C` (score · exp(C · dot), C = b / w = 1.0); runs queued
(p4_finalz3).

Logistic fusion (`phase4/fuse.py`, fitted on DEV pairs: same superfamily vs different fold; features log s, lDDT,
TM, cos t0, cos z3, log lengths) on the K2000 list without CSLS (measured 2026-12-15): DEV 0.926/0.691/0.301 vs base
0.927/0.704/0.298 (superfamily −0.013); TEST 0.917/0.676/0.234 vs 0.916/0.676/0.214. A pair classifier optimises
pooled separation, not per-query ranking: it raises pooled sensitivity at FDR on DEV (family 0.17 → 0.24) but
loses superfamily ROC5 on DEV, so by the DEV rule it is **not adopted**; the one-parameter log s + 0.5 cos(z3)
is. (The TEST fold gain of the fused score is noted but cannot be used: it was not visible on DEV.)

Length normalisation of the final score, s / min(L)^p (`phase4/norm_sweep.py`, K1000 sx+CSLS): DEV ROC5 falls
monotonically with p (p = 0: 0.925/0.696/0.296; 0.25: 0.924/0.690/0.294; 0.5: 0.922/0.678/0.286), while pooled
sensitivity at FDR rises (family 0.17 → 0.29). Ranking keeps the raw score; the normalised score is used only for
calibration (phase 6).

## Larger pools with stricter gates
Queued (p4_pool_gate): K 3000/5000 × T 35–60. So far K = 3000 adds nothing over 2000 at T = 35
(TEST 0.920/0.682/0.214).

## Gate check (offline emulation of `--final-z3`, all 11,202 queries; measured 2026-12-15)

| K (ms/query of the engine without final-z3) | base ROC5 all | log s + 0.5 cos(z3) all |
|---|---|---|
| 1000 (4.1) | 0.917/0.680/0.240 | 0.918/0.681/0.247 |
| 2000 (6.8) | 0.922/0.690/0.240 | **0.923/0.692/0.249** |
| 3000 (9.1) | 0.923/0.691/0.239 | 0.924/0.694/0.249 |

Target 0.920/0.680/0.245 at the cost of stock search (9.8 ms/query): **met by K = 2000 in emulation** (b chosen on
DEV; the plan's "held out by superfamily half" is replaced by the stricter fold-disjoint DEV/TEST split; TEST alone:
0.920/0.683/0.225). The engine runs (p4_finalz3, binary v5) must reproduce this within 0.002 before the gate counts
as met (final-z3 adds one 256-D dot product per rescored pair, negligible time).

## Held-out CATH check of log s + 0.5 cos(z3) (b from SCOPe DEV; measured 2026-12-15, topology-cluster bootstrap)

| K | CATH H / T ROC5 with final-z3 | Δ vs same list without it (H; T) | Δ vs 0p exhaustive (H; T) |
|---|---|---|---|
| 1000 | 0.708 / 0.148 | +0.0003 [−0.0010, +0.0014]; +0.0010 [−0.0005, +0.0025] | −0.023 [−0.035, −0.008]; −0.001 [−0.008, +0.007] |
| 2000 | 0.725 / 0.152 | +0.0012 [−0.0012, +0.0029]; +0.0015 [−0.0013, +0.0039] | −0.006 [−0.015, +0.003]; +0.003 [−0.004, +0.009] |

On CATH the term is neutral (all CIs include 0): the SCOPe TEST fold gain (+0.010) does not clearly transfer to
CATH topology. It does no harm, costs nothing, and stays in; the claim is limited to SCOPe.
