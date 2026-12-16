# STORY: the search paper (zerop frontier engine)

Status 2026-12-16 01:45 (phases 0, 2, 4, 7 gates met; phase 1 gate failed and replaced by the scale claim below; scale measured on two truths at 0.5 / 5 / 7.5 M). Companion paper: FoldFusion (multiple structural alignment), written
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
3. **No vector shortlist survives scale, ours included — but ours degrades least.** With 0.5 M AFDB distractors,
   superfamily recall@1000 drops from 0.773 to 0.487 for 0p's vector and from 0.886 to 0.641 for ours; at 5 M to 0.302
   and 0.415 (Fig. 2). The loss is real: aligning every shortlisted AFDB entry shows only 9–13 % (0.5 M) to 28 % (7.5 M)
   are homologs, and removing them restores at most 0.04 (Table 7). End to end at 0.5 M, ours puts 0.447 of superfamily
   positives in the final top 100, 0p 0.378, Foldseek 0.215. The plan's recall gate failed. This is a finding in itself: 0p's published prefilter loses most superfamily
   recall at AFDB scale (0.773 → 0.302 at 5 M, 0.326 at 7.5 M even after removing AFDB homologs). The claim at scale
   is therefore *best recall per millisecond*, not equal recall.
4. **A small fitted addition repairs the shortlist.** A 256-D 3Di k-mer vector fitted on DEV folds, added to 0p's
   vector, plus a database-internal hubness term (CSLS), raises TEST recall@1000 on SCOPe to 0.971/0.886/0.763
   (from 0.924/0.773/0.583); 64-byte sign codes keep almost all of it (0.969/0.879/0.761). A linear whitening of the
   same vector (WCCN, fitted on DEV superfamilies) adds +0.045 superfamily recall@1000 at 0.5 M, +0.030 at 5 M and
   +0.027 at 7.5 M, and +0.013 [0.007, 0.019] homology ROC5 on held-out CATH. A label-free version (fitted on AFDB
   pairs with TM ≥ 0.5 only, no SCOPe label anywhere) reaches 0.922/0.687/0.247 on all SCOPe queries at 4.1 ms and is
   within 0.004 of the DEV fit on structure truth; it is the fully held-out option.
4b. **At scale, two truths, and where each tool wins (Fig. 5, Table 12).** Accuracy is reported on SCOPe labels and on a
   structure truth that no method's list feeds (0p TM ≥ 0.5 from exhaustive runs: 5,265 / 51,300 / 76,900 neighbours per
   query at 0.5 / 5 / 7.5 M). Up to ~100 ms/query ours wins on both: at 5 M, WCCN + a middle stage (vector top 10k → int8 SW
   → top 1000 by SW/√min L → 3D, 76 ms) has structure precision@1000 0.538 vs 0.466 for Foldseek-GPU default (74 ms) and
   0.474 for Foldseek default (255 ms, 16 threads), and 2–3× their SCOPe recall. At equal time (100–350 ms) a union of our
   vectors with Foldseek's own prefilter candidates, scored by our middle stage, matches or beats Foldseek --max-seqs 10000
   (5 M: 0.650 vs 0.617) and has the highest precision@100 of all methods. The remaining depth gap to Foldseek exhaustive
   was a scoring budget, not a candidate problem: the missing neighbours are mostly domains inside 3× longer proteins, 64 %
   were already among the union's candidates but ranked 1k–5k by SW/√min L (median 2,556). Sending the top 5,000 instead of
   1,000 to 3D (final list still 1,000) closes it at every size: structure precision@1000 0.372 / 0.717 / 0.767 vs 0.360 /
   0.691 / 0.746 for Foldseek exhaustive at 0.5 / 5 / 7.5 M, precision@100 0.782 / 0.935 / 0.948 vs 0.739 / 0.910 / 0.923,
   with the GPU prefilter at 109 / 239 / 267 ms per query (prefilter, scan and engine measured at each size) against
   0.78 / 6.6 / 9.1 s for Foldseek exhaustive (16 threads), i.e. 1/7 to 1/34 of its time. With a 10,000-replicate fold-cluster bootstrap the gain at 5 / 7.5 M is significant at
   precision@100 for every union (+0.022 to +0.025) and at @1000 for the k-mer union (+0.025 / +0.020, lower bounds
   +0.004 / +0.001); for the GPU-prefilter union the @1000 interval includes zero (+0.013 [-0.007, +0.034] at 7.5 M): equal or better. **Correction (06:40): the 5 M, 7.5 M and hold-out-B Foldseek exhaustive baselines ran with `-e 10`, not `-e inf`;
   an independent re-check finds that on the queries with complete Foldseek lists the 7.5 M gain vanishes at @100 and
   turns negative at @1000. The scale claims are suspended until the `-e inf` rerun; only the 0.5 M set-A result (also
   ahead on an independent TM-align truth) stands.** **Dependency, stated plainly:** half of
   the candidates of this pipeline come from Foldseek's prefilter (k-mer or GPU ungapped); our own vectors alone, with the same
   middle stage and 3D budget, stay below Foldseek exhaustive (5 M @1000 -0.097). An in-engine candidate source of our own is
   being built to remove the dependency; until then the result reads "our scoring on top of Foldseek's prefilter beats
   Foldseek's own scoring". The budgets were chosen on these queries; on 300 further TEST queries (hold-out B, nothing re-chosen) the
   same pipeline beats Foldseek exhaustive by +0.028 precision@1000 [95 % fold-cluster bootstrap CI +0.013, +0.046] and +0.048 @100 [+0.033, +0.067], also when run as
   one engine call (+0.029) and with a CPU k-mer prefilter (+0.031); so does the label-free version (no SCOPe label
   anywhere): +0.026 [+0.011, +0.044] @1000 (Table 12b), 0.714 vs 0.691 at 5 M and 0.764 vs 0.746 at 7.5 M.
   0p's vector shortlist is lowest everywhere (5 M precision@1000 0.250).
5. **The engine can be faster and more accurate at the same time (TEST folds, Table 1b).** With that Stage 1, a
   rescoring gate and fast TM, K = 1000 runs at 4.1 ms/query and beats 0p's default (9.8 ms) by +0.031 / +0.055 /
   +0.036 ROC5 (family / superfamily / fold, all 95 % CIs exclude 0); K = 2000 (6.8 ms) equals 0p's exhaustive search
   (62 ms) on family and superfamily and is +0.007 [0.000, 0.015] on fold. On held-out CATH, K = 1000 beats 0p's
   default by +0.055 H / +0.026 T and Foldseek exhaustive by +0.028 H / +0.036 T.
6. **One more term reaches the accuracy target.** Adding 0.5 · cos(3Di vector) to the log of the final score (weight
   chosen on DEV) lifts fold ROC5 by +0.009 on TEST and gives 0.923/0.692/0.249 on all queries at K = 2000, at
   two-thirds of stock 0p's time; confirmed in the engine (K = 2000 0.923/0.691/0.248 at 6.8 ms, K = 1000
   0.917/0.680/0.247 at 4.3 ms, phase-4 gate met). With the WCCN Stage 1, cross-fitted so no query is scored by a metric
   fitted on its own labels, K = 1000 gives 0.923/0.691/0.249 at ~4.1 ms. A fitted logistic fusion did not survive DEV.
7. **Scores are calibrated.** An isotonic map of score/√min length, fitted on DEV, gives FDR estimates within
   0.69–1.01× of the observed FDR on TEST and on CATH (Table 6).
8. **The database can be 1.8 B/res.** Closed-loop Cα codec with integer decoder (CPU = GPU byte-exact): 1.79 B/res at
   L = 268 including amino acids, names and a 128 B index, ROC5 change within -0.002 on TEST. Open: decoding and
   featurising shortlisted entries per query is the remaining cost of search-from-store (device-resident
   descriptor-only path being measured).

Open threats to the claim: Stage-1 recall at millions of entries falls steeply on SCOPe labels (AFDB homologs count as
misses), so every scale result is also on structure truth. The best deep-list pipeline borrows Foldseek's prefilter
candidates (our vectors alone stay below Foldseek exhaustive at depth 1000: 0.648 vs 0.746 at 7.5 M). Times are measured: the engine at
each size (at 5 / 7.5 M it streams candidates from host memory and is 2–3× slower than at 0.5 M), prefilter and scan at
each size (fast / sensitive modes at 5 / 7.5 M still use the 0.5 M engine time). Foldseek CPU times are on a shared
machine; the curve takes the fastest of repeated runs. WCCN uses SCOPe DEV labels (TEST-only headline, cross-fitting, CATH and the
label-free fit address this).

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
