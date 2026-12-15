# STORY: the search paper (zerop frontier engine)

Status 2026-12-15 (start of the work). Companion paper: FoldFusion (multiple structural alignment), written
separately; this paper stands alone and shares only benchmark definitions, terms and `style.py`.

## Claim (to be earned, not yet shown)
One GPU structure-search tool that, on the same machine and on benchmarks not used for tuning, is at the same time
**more accurate** (SCOPe40 and CATH S40 ROC5 at family/superfamily/fold resp. S35/homology/topology), **faster**
(ms/query on an A40 and on 16 CPU threads) and **smaller** (bytes per residue of the whole database, index
included) than 0p (Boger & Doudna 2026, upstream 71130bf) and Foldseek.

Why 0p cannot follow without changing its identity: every gain comes from fitted parts that a zero-parameter
method excludes (hubness-corrected and compressed prefilter vectors, a learned residue alphabet, a context-model
coordinate codec). All fitted parts are trained on SCOPe40 folds disjoint from the reported queries.

## Argument in order (figures and tables)
| # | Question | Item | Status |
|---|---|---|---|
| T1 | Do we measure 0p and Foldseek the way their authors do? | Table 1: published vs reproduced numbers (SCOPe40, CATH S40, HOMSTRAD/MALIDUP/MALISAM) | preliminary (reproduction done for CATH and alignment panels; SCOPe40 queued) |
| F1 | Where does accuracy get lost and where does time go? | Fig. 1: (a) ROC5 vs shortlist size for 0p, (b) GPU time breakdown | planned (data: A40 baseline, k-sweep queued) |
| F2 | Does a small, corrected prefilter keep homologs at millions of entries? | Fig. 2: shortlist recall vs budget with 0.5 M to 4 M AFDB distractors and AFDB Clusters; bytes/entry | planned (phase 1, kill gate) |
| F3 | Can the GPU engine be both faster and as accurate? | Fig. 3: ms/query vs ROC5 for 0p, Foldseek, ours (gate, single SW, cascade) | planned (phases 2–4) |
| F4 | How small can the database be without losing accuracy? | Fig. 4: bytes/residue vs ROC5 loss (codec rates, AFDB and SCOPe) | planned (phase 5) |
| F5 | Are the scores calibrated? | Fig. 5: reported vs observed FDR on held-out folds and CATH | planned (phase 6) |
| T2 | The head-to-head | Table 2: size, build time, ms/query (GPU, 16-thread CPU), ROC5 with paired cluster-bootstrap CIs, on SCOPe40-test, CATH S40, AFDB scale | planned (phase 8) |

## Evidence rules
- Exclusive positives (as 0p's paper), inclusive in the supplement; every difference with a 95 % CI from a
  10,000-replicate paired cluster bootstrap over folds (SCOPe) or topologies (CATH).
- Our own fold-disjoint SCOPe40 split (the paper's query lists are unpublished): 1,194 folds, DEV = 392 folds /
  3,388 domains (fitting, tuning), TEST = 802 folds / 7,814 domains (claims). 11,202 backbone-complete domains.
- CATH S40 v4.2.0 (30,744 domains, our 1,000-query panel) is never used for tuning.
- Structure-only (amino-acid weight 0) and +sequence (1.4) are reported separately.

## Limits known now
- The paper's own query panels are not public; absolute levels on our panels differ (CATH: 3–4 pp lower for both
  0p and Foldseek; relative gains reproduce). Claims are made on paired differences on our panels.
- The AFDB scale set is a sample of AFDB50 (v6) plus AFDB Clusters representatives, not the paper's exact
  "AFDB Clusters 2.0M" list.
