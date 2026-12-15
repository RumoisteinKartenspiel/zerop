# STORY: the search paper (zerop frontier engine)

Status 2026-12-15 17:45 (phases 0, 2 mostly done; phase 1 running; phase 5 by helper). Companion paper: FoldFusion (multiple structural alignment), written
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
| F1 | Where does accuracy get lost and where does time go? | Fig. 1: (a) ROC5 vs shortlist size for 0p, (b) GPU time breakdown | preliminary figure in paper.ipynb |
| F2 | Does a small, corrected prefilter keep homologs at millions of entries? | Fig. 2: shortlist recall vs database size (0.5 M to 7.5 M AFDB distractors, AFDB Clusters v3) | preliminary (phase 1b running) |
| F3 | Can the GPU engine be both faster and as accurate? | Fig. 3: ms/query vs ROC5 for 0p, Foldseek, ours (gate, single SW, cascade) | preliminary (SCOPe all queries; settings not frozen) |
| F4 | How small can the database be without losing accuracy? | Fig. 4: bytes/residue vs ROC5 loss (codec rates, AFDB and SCOPe) | preliminary table (codec helper) |
| F5 | Are the scores calibrated? | Fig. 5: reported vs observed FDR on held-out folds and CATH | planned (phase 6) |
| T2 | The head-to-head | Table 2: size, build time, ms/query (GPU, 16-thread CPU), ROC5 with paired cluster-bootstrap CIs, on SCOPe40-test, CATH S40, AFDB scale | planned (phase 8) |

## What the data say so far (preliminary, development numbers)
1. **The baselines are measured correctly.** Upstream 0p on the A40 reproduces our earlier reference exactly
   (0.887/0.622/0.204 at K = 1000, 110 s); exhaustive +sequence gives 0.923/0.690/0.235 (paper: 0.912/0.688/0.235 on
   its own panel). CATH and the alignment panels reproduce within CIs (Table 1).
2. **0p's accuracy is bought with shortlist length, and its time with 3D rescoring.** ROC5 rises monotonically from
   K = 300 to exhaustive; at K = 1000 rescoring is 73 % of GPU stage time (Fig. 1). This is the gap the paper fills.
3. **The zero-parameter shortlist does not survive scale.** With 0.5 M AFDB distractors, recall@1000 of
   superfamily positives drops from 0.773 to 0.487 for 0p's vector (Fig. 2). (Caveat: AFDB contains true homologs that
   count as misses; values are lower bounds — to be quantified with Foldseek/0p labels on a subset.)
4. **A small fitted addition repairs the shortlist.** A 256-D 3Di k-mer vector fitted on DEV folds, added to 0p's
   vector, plus a database-internal hubness term (CSLS), raises TEST recall@1000 on SCOPe to 0.971/0.886/0.763
   (from 0.924/0.773/0.583); 64-byte sign codes keep almost all of it (0.969/0.879/0.761). Scale results pending.
5. **The engine can be faster and more accurate at the same time.** With that Stage 1, a rescoring gate and fast TM,
   K = 500 runs at 2.85 ms/query with 0.893/0.633/0.226 (0p default: 9.8 ms, 0.887/0.622/0.204); K = 2000 reaches
   0.919/0.684/0.239 at 6.9 ms, matching 0p exhaustive (62 ms) on superfamily and beating it on fold.
6. **The database can be 1.8 B/res.** Closed-loop Cα codec with integer decoder (CPU = GPU byte-exact): 1.79 B/res at
   L = 268 including amino acids, names and a 128 B index, ROC5 change within -0.002 on TEST. Open: decoding
   shortlisted entries per query is still ~4× too slow for search-from-store.

Open threats to the claim: fold-level target 0.245 not yet reached; all SCOPe settings so far chosen on all queries
(to be re-chosen on DEV and reported on TEST); CATH and scale results for our engine not yet run.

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
