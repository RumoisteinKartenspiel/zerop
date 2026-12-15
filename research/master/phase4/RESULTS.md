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
(p4_finalz3). Logistic fusion over all features (phase4/fuse.py) queued on the CPU queue.

## Larger pools with stricter gates
Queued (p4_pool_gate): K 3000/5000 × T 35–60. So far K = 3000 adds nothing over 2000 at T = 35
(TEST 0.920/0.682/0.214).
