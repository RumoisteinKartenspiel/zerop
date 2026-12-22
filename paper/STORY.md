# STORY: the search paper (zerop frontier engine)

**2026-12-22: superseded where it differs by the rewritten paper (paper.ipynb) and PLAN_2026-12-22.md, which lists the corrected claims.**

Status 2026-12-18 (update section below); earlier status 2026-12-16 01:45 (phases 0, 2, 4, 7 gates met; phase 1 gate failed and replaced by the scale claim below; scale measured on two truths at 0.5 / 5 / 7.5 M). Companion paper: FoldFusion (multiple structural alignment), written
separately; this paper stands alone and shares only benchmark definitions, terms and `style.py`.

## Update 2026-12-18: zerop v2 and the 1 B-structure databank (supersedes the claim below where they differ)
zerop v2 (Boger & Doudna, bioRxiv 2026.12.03.771265; upstream b369db8) is now the 0p baseline; v1 numbers stay as history.
The goal is restated by the owner: a search that scales to a **1 B-structure databank**, judged first by disk B/res, then by
ms/query, then by accuracy, always against zerop v2 and Foldseek-GPU (sub-experiment + extrapolation where a full run does not fit).

1. **v2 closes most of the accuracy gap (Table 13).** SCOPe40 TEST ROC5 fam / sf / fold: v2 GPU diag + 3D 0.910 / 0.662 / 0.200,
   v2 CPU 0.884 / 0.621 / 0.184. M1 (0p + CSLS) is now below v2 (sf −0.023 [−0.033, −0.013]); M2 (+ 3Di 3-mer) is above it at sf
   +0.011 [+0.001, +0.020] and fold +0.016 [+0.002, +0.032]. CATH unseen sf / topology: v2 0.860 / 0.296, M2 0.865 / 0.314.
2. **Simplest model that beats v2: A3** = union of v2's own diag shortlist with a 0p + CSLS shortlist, scored by v2.
   +0.009 / +0.017 / +0.011 vs v2 diag + 3D, all CIs exclude 0; CATH 0.872 / 0.318. No learned part, one unfitted correction.
   3Di-free M2 (test B) fails (sf −0.043 vs v2): the 3Di alphabet carries M2's gain. CSLS on final scores (A2) hurts.
3. **The 1 B claim (Table 14).** Compact configuration = 32 B ITQ codes on the GPU + exact rerank + lossy Cα store (δ 0.45 Å):
   **1.68 B/res measured on the whole 7.5 M store** (1.259 B/res coordinates + 33 B/entry codes + 0.30 B/res 3Di), 0.44 TB at
   1 B structures, vs 17.88 B/res (4.68 TB) for v2 and 11.08 B/res (2.90 TB) for Foldseek-GPU; 33 B/entry GPU memory vs 2,762
   and 528. Lossy coordinates leave 7.5 M precision unchanged under the TM-align truth (P@100 / P@1000 0.939 / 0.694 both).
4. **Speed (Table 15).** zerop_compact v2 (byte-identical output) + GPU z3 (21× faster, identical codes) + warm int8 z3 rerank
   from host RAM (8 ms per 30k shortlist; rebuilt from 3Di at load, so not on disk): 367 ms/query at 7.5 M (measured stage sum;
   lossy decode not yet timed) vs Foldseek-GPU 94 and v2 558; at 1 B (est) 410 vs 1,195 and 27,606. Host-side candidate
   featurisation is still the bottleneck; a fused GPU featurise + align kernel is the next step.
5. **Accuracy cost of the fast setting.** K 3,000 at 7.5 M: P@100 / P@1000 0.874 / 0.459 (0p-TM truth) vs Foldseek-GPU 0.861 /
   0.524 and v2 0.925 / 0.623; TM-align truth 0.939 / 0.694 vs 0.883 / 0.588 and 0.950 / 0.751. The 30k-shortlist setting
   matches v2 under TM-align at depth 1000 (0.950 / 0.766) but takes seconds per query. Claim wording therefore: "an order of
   magnitude smaller than v2 and Foldseek-GPU, faster than both at 1 B (est), with top-100 precision between them"; depth-1000
   precision is a stated limit.
6. **1 B hypotheses (research/master/HYPOTHESES_1B.md).** T1 profile feedback: no gain after alignment. T3: true homologs per query
   grow ∝ N, so fixed-K recall is not comparable across N; we report P@K. T4: reference-based coordinate coding loses to delta
   coding. T5: a kNN graph gives +12 % recall at budget 1,000 for 200 B/entry (not adopted: bytes). T2 band score: speed only.

## Claim (to be earned, not yet shown)
One GPU structure-search tool that, on the same machine and on benchmarks not used for tuning, is at the same time
**more accurate** (SCOPe40 and CATH S40 ROC5 at family/superfamily/fold resp. S35/homology/topology), **faster**
(ms/query on an A40 and on 16 CPU threads) and **smaller** (bytes per residue of the whole database, index
included) than 0p (Boger & Doudna 2026, upstream 71130bf) and Foldseek.

Why 0p cannot follow without changing its identity: every gain comes from fitted parts that a zero-parameter
method excludes (hubness-corrected and compressed prefilter vectors, a learned residue alphabet, a context-model
coordinate codec). All fitted parts are trained on SCOPe40 folds disjoint from the reported queries.

**Main Foldseek competitor: the official Foldseek-GPU** (foldseek-gpu da3e122, the release at mmseqs.com; Kallenborn et
al., Nat. Methods 2025). It is a GPU/CPU hybrid: the ungapped 3Di+AA prefilter runs on the GPU (database GPU-resident via
`gpuserver`), the gapped 3Di+AA alignment stage (`structurealign`) runs on CPU threads (16 here). Our engine runs every stage
on the GPU (Stage-1 scan, SW, 3D rescoring) with the host only feeding data. Time comparisons therefore state GPU + 16 CPU
threads for Foldseek-GPU, 16 CPU threads for Foldseek CPU (d609cff) and one A40 for ours and 0p; Foldseek-GPU is the time
reference in every table where Foldseek appears (Table 2a, Tables 9 / 12), with the same `-e` / max-seqs settings as the
protocol and the exact command lines recorded.

**Foldseek-GPU head to head (Table 2a; GPU 6, database GPU-resident via gpuserver, 3 timed repeats, wall time incl. the
16-thread gapped alignment; machine load 75-91 of 192 cores recorded; exact command lines in the table).**
- SCOPe40 TEST folds (7,814 queries), ROC5 family / superfamily / fold: Foldseek-GPU default 0.879 / 0.573 / 0.125 at
  6.6 ms/query; with `--max-seqs 11211 -e inf` (all targets, the largest setting) 0.897 / 0.602 / 0.136 at 56 ms, identical
  to Foldseek CPU exhaustive (Δ <= 0.001). Our tool default 0.920 / 0.681 / 0.225 at 4.1 ms/query (engine, GPU 6 alone):
  +0.040 [+0.029, +0.054] / +0.108 [+0.087, +0.130] / +0.100 [+0.076, +0.130] vs Foldseek-GPU default and +0.023
  [+0.014, +0.033] / +0.079 [+0.061, +0.098] / +0.089 [+0.066, +0.119] vs its largest setting (paired fold-cluster
  bootstrap). sens@FDR is close: 1 % 0.206 (ours) vs 0.216 (Foldseek-GPU default) / 0.214 (max), 5 % 0.366 vs 0.356, 10 %
  0.428 vs 0.406 / 0.411; at 1 % FDR Foldseek-GPU is ahead.
- CATH S40 (1,000 queries, nothing tuned on CATH), ROC5 homology / topology: Foldseek-GPU default 0.627 / 0.092 at 7.4 ms;
  `--max-seqs 30744 -e inf` 0.680 / 0.111 at 141 ms (= Foldseek CPU exhaustive 0.680 / 0.111 at 129 ms). Ours K1 1000
  0.721 / 0.153 at ~5 ms: +0.094 [+0.074, +0.116] / +0.061 [+0.040, +0.092] vs Foldseek-GPU default and +0.041
  [+0.026, +0.060] / +0.041 [+0.027, +0.064] vs its largest setting (topology-cluster bootstrap).
- Time split (fair comparison): Foldseek-GPU = ungapped prefilter on the GPU + gapped alignment on 16 CPU threads; ours =
  all stages on the GPU; our ms are engine-internal (DB open excluded), Foldseek's are process wall times with a resident
  GPU database. On SCOPe40 Foldseek-GPU default is no faster than Foldseek CPU default (6.6 vs 6.8 ms): the CPU alignment
  stage dominates at this size.

## Argument in order (figures and tables)
| # | Question | Item | Status |
|---|---|---|---|
| T1 | Do we measure 0p and Foldseek the way their authors do? | Table 1: published vs reproduced numbers (SCOPe40, CATH S40, HOMSTRAD/MALIDUP/MALISAM) | preliminary (reproduction done for CATH and alignment panels; SCOPe40 queued) |
| F1 | Where does accuracy get lost and where does time go? | Fig. 1: (a) ROC5 vs shortlist size for 0p, (b) GPU time breakdown | preliminary figure in paper.ipynb |
| F2 | Does a small, corrected prefilter keep homologs at millions of entries? | Fig. 2: shortlist recall vs database size (0.5 M to 7.5 M AFDB distractors, AFDB Clusters v3) | preliminary (phase 1b running) |
| F3 | Can the GPU engine be both faster and as accurate? | Fig. 3: ms/query vs ROC5 for 0p, Foldseek, ours (gate, single SW, cascade) | preliminary (SCOPe all queries; settings not frozen) |
| F4 | How small can the database be without losing accuracy? | Fig. 4: bytes/residue vs ROC5 loss (codec rates, AFDB and SCOPe) | preliminary table (codec helper) |
| F5 | Are the scores calibrated? | Fig. 5: reported vs observed FDR on held-out folds and CATH | planned (phase 6) |
| T2 | The head-to-head | Table 2 / 2a: ms/query (GPU, 16-thread CPU), ROC5 and sens@FDR with paired cluster-bootstrap CIs vs 0p, Foldseek CPU and Foldseek-GPU, on SCOPe40-test, CATH S40; AFDB scale in Tables 9 / 12 | measured: Table 2a (SCOPe40 TEST + CATH S40, Foldseek-GPU first-class); scale in Tables 9 / 12 |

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
   1,000 to 3D (final list still 1,000) narrows it. **Final numbers against Foldseek exhaustive with the protocol setting
   (`--exhaustive-search 1 -e inf`), structure truth, fold-cluster bootstrap (10,000 replicates):**
   - 0.5 M, set A (budgets chosen here): precision@100 0.781 vs 0.740 (+0.041 [+0.027, +0.056]); @1000 0.370 vs 0.360
     (+0.011 [-0.003, +0.026]); GPU-prefilter pipeline 108 ms/query on GPU 6 vs 781 ms for Foldseek exhaustive (16 threads).
   - 0.5 M, hold-out B (300 further TEST queries, nothing re-chosen): @100 +0.033 [+0.021, +0.045], @300 +0.024
     [+0.013, +0.035], @1000 -0.002 [-0.012, +0.008]; the same in one engine call, with the k-mer prefilter and label-free.
   - Independent truth (TM-align, exact, re-computed by an independent verifier on all list members, 0.5 M set A): @100
     +0.037, @1000 +0.043 (normalised by the shorter chain; +0.021 / +0.014 by query length), all CIs above zero; the 0p-TM
     truth uses the same scorer as our pipeline and scores all our pairs but not 14 % of Foldseek's top 1000.
   - 5 M / 7.5 M: **provisional.** The Foldseek exhaustive baselines there ran with `-e 10` (short lists for 22 of 300 queries
     at 7.5 M); against those our pipeline reads 0.717 / 0.767 vs 0.691 / 0.746 @1000, but on the 278 complete queries the
     7.5 M gain is +0.003..+0.005 @100 (n.s.) and -0.014..-0.007 @1000. The `-e inf` rerun is running (`p8_fs_exh_einf`).
   So the defensible claim is: **better at the top of the list, equal at depth 1,000, at 1/7 of Foldseek exhaustive's time at
   0.5 M**; at 5 / 7.5 M the time ratio is 1/27 to 1/34 and the accuracy comparison awaits the rerun.
   **Against Foldseek-GPU, the main Foldseek competitor (7.5 M, GPU 6, structure truth; Foldseek-GPU = GPU prefilter +
   16-thread gapped alignment):** our middle stage (vector top 10k → SW → 3D on 1k) takes 77 ms (0.82× Foldseek-GPU default's
   94 ms) at precision@100 / @1000 0.916 / 0.594 vs 0.861 / 0.524; with 3D on the top 3k, 95 ms (0.54× Foldseek-GPU
   --max-seqs 10000's 175 ms) at 0.917 / 0.645 vs 0.898 / 0.662 (ahead at the top, slightly behind at depth); the GPU
   union with 3D on 5k, 274 ms (1.6×), 0.945 / 0.759. Fast / default / sensitive modes (20-35 ms) reach 0.86-0.89 @100,
   i.e. Foldseek-GPU default's precision@100 at a quarter to a third of its time. (Foldseek-GPU default as shipped; --max-seqs 10000
   with -e 10 like the CPU max-seqs rows; an -e inf Foldseek-GPU run at scale was not made.)
   **Dependency:** half of the candidates come from Foldseek's prefilter (k-mer or GPU ungapped). Our vectors alone, with the
   same middle stage and 3D budget, stay well below Foldseek exhaustive at depth (5 M @1000 -0.097). A first in-house
   candidate source (k-means states of 0p features, k-mer or exhaustive ungapped) reached a third of Foldseek's prefilter
   coverage and was stopped (phase 1 RESULTS): the result is "our scoring on Foldseek's prefilter candidates", not a
   replacement of Foldseek.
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
- **Foldseek-prefilter dependency:** the deep-list result uses Foldseek's prefilter for half of the candidates; our own
  candidate sources do not yet replace it (phase 1 RESULTS, own-prefilter attempt).
- **Truth definition:** structure truth = 0p TM-score >= 0.5 (shorter chain) from exhaustive 0p runs, capped at the top
  50,000 per query and chunk (the cap still holds TM >= 0.5 rows for every query); it shares the scorer with our pipeline.
  An independent TM-align truth (verifier, 0.5 M) keeps the conclusions and widens our lead at @1000.
- **Scale accuracy is provisional:** Foldseek exhaustive at 5 / 7.5 M ran with -e 10; rerun with -e inf pending.
- Timings: final engine and Foldseek-GPU times on GPU 6 (A40) with other users' CPU load (~30-50 of 192 cores); the
  quiet-machine CPU repeat (`p8_zz_cpu16_quiet`) waits for load < 24 and had not run at 07:15.
- The paper's own query panels are not public; absolute levels on our panels differ (CATH: 3–4 pp lower for both
  0p and Foldseek; relative gains reproduce). Claims are made on paired differences on our panels.
- The AFDB scale set is a sample of AFDB50 (v6) plus AFDB Clusters representatives, not the paper's exact
  "AFDB Clusters 2.0M" list.
