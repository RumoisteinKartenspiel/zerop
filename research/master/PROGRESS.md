# zerop master plan: progress log (zerop lead, GPU 6)

Plan: `/home/noahh/zerop/docs/MASTER_PLAN.md`. Branch `frontier-engine` in `/home/noahh/zerop` (from `compact-store`).
Work directory: this folder. RAM disk: `/dev/shm/zerop_master`. Rules: `/home/noahh/frontier_testbed/SHARED.md`.

## Status overview

| Phase | Status (18:53 UTC, from date) | Gate |
|---|---|---|
| 0 benchmarks/baselines | done (write-up with TEST CIs, Foldseek table); inclusive table and Foldseek CIs computed/queued; quiet-machine CPU timing repeats open | sf/fold within 0.002 of paper's exhaustive +seq; family +0.011 (different panel); CATH/aln within CIs |
| 1 shortlist at scale (kill gate) | decided; now the main open problem: middle stage (p1f), learned map on AFDB-only labels (p1i/p1j), multi-vector (p1h), structure truth (p1g), WCCN (p1e) queued | **FAILED**: no design reaches 0.924/0.773/0.583 at 5 M (best ≤128 B: 0.730/0.409/0.152 @1000); contamination ≤ 0.02; plan adapted (two-level index, relative scale claims, learned metric: WCCN +0.026 sf on plain SCOPe, scale test queued) |
| 2 GPU engine speed | done; DEV gate check | literal gate not met with stock Stage 1 (4.8 ms); met with our Stage 1 (K1000 4.1 ms, TEST +0.031/+0.055/+0.036 vs stock) |
| 3 native Stage 1 | done on SCOPe/CATH; DEV-only CSLS check; 54 M Stage-1 timing queued | engine = emulation (equal ROC5) |
| 4 cascade | final-z3 chosen on DEV; fusion rejected; engine run queued | met in emulation on all queries (K2000 0.923/0.692/0.249 at 6.8 ms); neutral on CATH |
| 5 database codec | helper done; breakdown measured; device-resident shortlist path written, benchmark queued | 1.788 B/res, ROC5 within -0.002; search-from-store time not met (descriptors are 15 % of featurize time; estimate ≈ 11 ms/query at K1000) |
| 6 calibration | done (preliminary) | MET: observed/claimed FDR 0.69-1.04 on SCOPe TEST and CATH, all modes |
| 7 one tool | prototype + `--calibrate` + 8 unit tests; end-to-end test queued | pending e2e |
| 8 head-to-head | draft (SCOPe TEST, CATH, sizes); Foldseek at scale + CPU-16 ours queued | pending |

Timing convention: wall times are engine searches with query vectors already in the DB (same for 0p and ours).
Query-side vector cost (measured 17:22): 55-D features + 512-D t0 = 2.97 ms/query on 1 thread (0.23 ms/query wall
on 16 threads, zerop_compact feat-set), needed by 0p too; our extra 3Di vector = 0.27 ms/query on 1 thread (Python).

## Log

### 2026-12-15 setup
- Branch `frontier-engine` created from `compact-store` (e8c12ae); first commit fd1fb41 = docs/MASTER_PLAN.md.
- Commit trailer: the SHARED.md names "Claude Fable 5.2"; the session's attribution rule names the actual model
  ("Claude Opus 5.5"). I use the accurate one.
- Upstream: `ronboger/zerop` main = 71130bf (cloned to `upstream/`). Since the fork point 537e1ed only `src/` (CLI,
  lolalign, CRC thresholds, webapp) changed; **`cpp/` engines are identical** to compact-store's, so upstream engine
  numbers = stock engine numbers (to be re-measured from the upstream build anyway).

### AFDB50 distractor sample (data/afdb50_sample)
- Source: Foldseek `databases Alphafold/UniProt50` tarball `https://foldseek.steineggerlab.workers.dev/afdb50.tar.gz`
  (122.6 GB, AFDB v6 model names). The tarball holds a Foldseek DB (aa, 3Di, CA, headers); zerop is CA-only, so this is
  enough for zerop features, 3Di vectors and Foldseek itself.
- Economy: the tarball is streamed once (sequential 1 GB range requests with retries, `phase0/afdb/feed.sh`) through
  `gzip -dc` into `phase0/afdb/tarsample` (C++, written here), which keeps a deterministic random subset: key kept iff
  splitmix64(key) < 0.06·2^64. Same rule for every member, so aa/3Di/CA/header stay consistent; nested subsets
  (0.5 M / 2 M / 5 M) are obtained by lowering the threshold. Verified on a 300-entry test DB in both member orders:
  output byte-identical to `foldseek createsubdb`.
- Download speed about 40 MB/s (parallel ranges do not help): about 1 h for one pass.
- 13:05 restart of the stream (attempt 1 stalled at chunk 7 for > 4 min; also wanted the AFDB Clusters set, see
  below). `feed.sh` now aborts a range that drops below 2 MB/s for 60 s and retries it.

### 2026-12-15 13:10 owner instructions received: PROTOCOLS.md + PAPER_NOTEBOOK.md (binding); plan adapted
Consequences adopted (details in the phase sections as they are done):
1. **Query sets.** The paper's q1000 (999 dev queries) and 10,203/6,089 held-out lists are *not* in the upstream
   repo (`benchmarks/paper_repro/core/panel_common.py` reads them from an unpublished receipt
   `DATA/queue_v2/T097/scores/receipt.json`). So: own split by whole SCOP folds, published in the repo
   (`paper/data/scope_split_folds.tsv`): DEV folds (all fitting/tuning) and TEST folds (headline numbers), plus
   all-queries numbers. Fitted parts (ITQ, alphabet, 3Di-vector basis, codec models, calibration, thresholds) are
   trained on DEV-fold domains only. Superfamily halves of the old notes are replaced by this.
2. **11,202 backbone-complete SCOPe40 set** for everything compared with the paper.
3. **Metrics**: exclusive positives (as before) and inclusive; every difference with a 10,000-replicate paired
   cluster bootstrap over whole folds (SCOPe) / topologies (CATH).
4. **CATH v4.2.0 S40** (30,744 domains, own 1,000-query panel; theirs is unpublished) = second benchmark (helper).
5. **Residue alignment**: HOMSTRAD (800) / MALIDUP (241) / MALISAM (130) pairs, exact F1, Prec±4, aligned LDDT,
   TM (helper).
6. **Reproduce first** (paper headline numbers); 16-thread CPU timings next to GPU timings, same machine/day.
7. **Scale set**: AFDB Clusters. The AFDB stream now also keeps every AFDB50 entry whose accession is an AFDB
   Clusters representative (v3 = 2,302,908 reps, Barrio-Hernandez 2023; v6 = 2,597,930; union 4,687,776
   accessions, `data/afdb50_sample/clusters/`). The paper's "AFDB Clusters 2.0M (2.03 M proteins)" matches neither
   count exactly: see open questions.
8. **Paper notebook**: `paper/` in the repo branch (STORY.md up to 5 pages, paper.ipynb, supplement.ipynb,
   data/*.csv, figures/, make_paper.sh, style.py copied to `papers/style.py`). Search paper stands alone
   (separate from FoldFusion; shared benchmark terms and style only).

## Open questions for the owner
1. The paper's SCOPe40 query lists (999 development, 10,203 held-out, 6,089 fold-disjoint) and the CATH S40
   1,000-query panel are only in the unpublished Zenodo deposit. Without them the published headline numbers
   (exhaustive 0.912/0.688/0.235 on the 999 queries) cannot be reproduced on the same queries; I reproduce on all
   11,202 queries and on our own fold-disjoint split instead. If the lists can be obtained, they drop in.
2. "AFDB Clusters 2.0M (2.03 M proteins)": the public AFDB Clusters tables have 2,302,908 (v3) and 2,597,930 (v6)
   representatives; no simple filter (pLDDT > 70, length >= 50, non-dark) gives 2.03 M. I use the v3
   representatives that are present in the AFDB50 v6 Foldseek DB unless the exact list is provided.
3. The paper excludes "2 short/incomplete chains" from SCOPe40 without naming them; I exclude d2ciob_ (5 residues)
   and d1bi6.2 (11 residues). The 7 Cα-only domains are identified exactly.

### Phase 0 status (14:25)
- Upstream 71130bf built (CPU + CUDA sm_86) in `upstream/`. GPU re-baseline on GPU 6 (hand-run before the queue
  existed, `phase0/q_upstream.log`): sub 20.65/20.73/20.56 s, all 109.75/109.92 s, 0.887/0.622/0.204 — identical to
  the A40 notes. Full baseline set now in the queue (p0_up_gpu_k1000, p0_up_gpu_dense, p0_up_gpu_ksweep, p0_up_cpu16,
  p0_foldseek_scope; the first Foldseek job failed for a missing `-a`, fixed and re-queued).
- 11,202 set: the 7 Cα-only domains are exactly identifiable in Foldseek's scop40pdb files (reconstructed N/C/O have
  atom serial 0, B 20.00): d1c53a_, d1mlia_, d1qcrd2, d2at2a2, d2dtra3, d2ilaa_, d2mysb_ (d2mysb_ is the one the paper
  names). The "2 short/incomplete chains" are not named in the paper; I exclude the two shortest, d2ciob_ (5 res) and
  d1bi6.2 (11 res) — assumption, listed as open question 3.
- Fold-disjoint split (`phase0/split/`, also `research/master/phase0/` and `paper/data/scope_split_folds.tsv`):
  1,194 folds, seed 20261215; DEV 392 folds / 3,388 domains, TEST 802 folds / 7,814 domains.
- Evaluator `bin/zeval.py` (exclusive + inclusive positives, FP = other fold, 10,000-replicate fold-cluster
  bootstrap, paired differences). `bin/zeval_runs.py` adds all/dev/test evaluations to run records.
- Helpers (verified by re-evaluating their outputs myself):
  - CATH S40 v4.2.0 (`h_cath/`): 30,744 domains exactly; own 1,000-query panel (seed 20261215, uniform among the
    30,328 domains with an exclusive positive). Exhaustive 0p +seq S35/H/T 0.990/0.731/0.149 (paper 0.995/0.760/0.190),
    Foldseek exh 3Di+AA H/T 0.680/0.111 (paper 0.712/0.145): absolute 3–4 pp lower for both tools; gains reproduce
    (+5.11 [3.71, 6.45] / +3.78 [2.49, 5.72] pp vs paper +4.82/+4.55). Re-evaluated `gpu_dense_r3d_aa14.tsv` myself:
    0.9901/0.7308/0.1489, matches. 16-thread CPU 0p k1000 r3d 13.7 ms/q; GPU 9.4 ms/q; Foldseek default 8.0 ms/q.
  - Residue alignment (`h_aln/`): MALIDUP 241 and MALISAM 130 (full databases), HOMSTRAD own random 800 pairs
    (paper list unpublished). 0p structure-only F1 0.666/0.424/0.862 vs paper 0.668/0.429/0.870; Foldseek 3Di exh
    0.593/0.318/0.820 vs 0.592/0.314/0.824. Re-scored MALIDUP 0p myself: F1 0.6660. Reproduced.
- Paper skeleton committed (8d28411): `paper/{STORY.md,style.py,build_data.py,make_notebooks.py,make_paper.sh}`,
  Table 1 (published vs reproduced) and Tables S1–S4. style.py copied to `papers/style.py`.
- Installed into env (pip): matplotlib, pandas, jupyter, nbconvert, nbformat, nbclient, ipykernel.

### Phase 2 status (14:25): engine `cpp/zerop_fe_gpu.cu` (copy of the stock GPU engine + additions)
- Added: `--cands-tsv` (also with a separate query DB), rescoring gate `--gate-thresh T [--gate-mode]` (CPU-engine
  semantics: stat < T → no 3D rescoring, score = rejected tail ordered by forward score), optional
  `--gate-two-pass` (forward-only pass, then fwd+rev for forward survivors), `--len-norm P` (score / Lq^P), output in a
  background writer thread, stage-3 profiling timers, gate counters in the timing JSON. Binary snapshot
  `bin_fe/zerop_fe_gpu_v1`.
- Quick checks (2,000-query subset, direct runs under the GPU lock, `phase2/runs/`):
  - no gate: 0.899/0.640/0.215, identical metrics to stock; 19.5 s (stock 20.6 s; TSV writing hidden).
  - gate 43.3 single pass: 0.898/0.637/0.214 (= the CPU engine's gate result), 10.4 s, 25.0 % of pairs rescored;
    **scores identical to the ungated run for all 499,562 kept pairs**.
  - gate 30: 0.899/0.640/0.216 (= stock), 47.7 % rescored, 15.9 s (two-pass variant).
  - two-pass skip-rev is slower (forward pass keeps 70 % at T = 43.3; stage 2 5.0 → 6.5 s): kept as an option, off.
  - Negative result: a "certified" gate (rescore in descending stage-2 score until the M-th best final score exceeds
    the next stage-2 score, using final ≤ s1) needs 490–910 of 1000 pairs per query for M = 20–200, because the
    median final/s1 ratio is 0.20. Not pursued.
- Queued: p2_gate_sweep (T ∈ {none,15..50} × tm-fast1, all queries); threshold to be picked on DEV folds.

### 17:15 update (all numbers measured, GPU 6 A40, SCOPe40 all 11,211 queries, harness metric unless noted)
**AFDB sample: complete.** Stream finished 14:51 (EXIT 0), 7,503,768 entries, indices sorted by key. Post-processing
(15:14): `data/afdb50_sample/vec/afdb.t0f16` (zerop Stage-1 vectors via `zerop_compact --vec-out`; checked on SCOPe:
cos ≥ 0.995 to prep tier0 for 11,210/11,211, 1 empty 5-residue entry), `vec/afdb.z3i8.npy` (DEV-fitted 3Di vectors),
`vec/clusters_v3.idx.npy` (1,595,979 of 2,302,908 v3 reps are in the sample), `zc/` lossless compact store
(13.7 GB). `raw_tmp` is empty. `READY` written 17:13. Disk: 543 GB free on /.

**Phase 0:** upstream baselines collected (`research/master/phase0/RESULTS.md`, draft). Exhaustive (dense) 0p:
+seq 0.923/0.690/0.235 (698 s), structure-only 0.914/0.679/0.233 (738 s); paper 0.912/0.688/0.235 and
0.901/0.674/0.235 (paper used its own 11,202 query panel; ours = all 11,211 harness metric — split metrics pending
from job zeval_runs_1). K sweep: K=5000 → 0.920/0.684/0.233 (408 s); accuracy is Stage-1 limited.
Foldseek SCOPe job still running on zerop_cpu.

**Phase 1a (`phase1/scope_recall.json`, TEST queries, SCOPe only):** recall@1000 fam/sf/fold:
t0 (stock) 0.924/0.773/0.583; sum0.5 (t0 + 0.5·z3) 0.960/0.854/0.698; **sum0.5 + CSLS 0.971/0.886/0.763**;
ITQ-512 bits (64 B) asym + CSLS 0.969/0.879/0.761; symmetric bits clearly worse. Phase 1b (scale) running now.

**Phase 2 (engine `bin_fe/zerop_fe_gpu_v1..v3`):**
- Gate sweep (stock Stage 1, K=1000): T=35 + tm-fast1: 54.1 s (4.8 ms/q), 0.887/0.621/0.204 (stock 110 s,
  0.887/0.622/0.204); T=43.3: 46.7 s, 0.885/0.619/0.202. tm-fast1 never changes metrics. Kept-pair scores identical
  (checked on sub). With stock Stage 1 the 4 ms target is not met within 0.002 (4.8 ms at -0.001).
- Native summed-vector Stage 1 (`--s1-extra`, extra fp16 GEMM block; = `--cands-tsv` result 0.910/0.665/0.234):
  **K=500 sx0.5 T=35 tmf: 31.9 s = 2.85 ms/q, 0.893/0.633/0.226 (better than stock on all levels)**;
  K=2000 sx0.5 T=35 tmf: 76.9 s = 6.9 ms/q, **0.919/0.684/0.239** (≥ stock exhaustive on sf/fold at 1/9 of its time).
- Queued p3_csls: CSLS bias in the engine (`--s1-bias`), a ∈ {0.25,0.5,1}, k ∈ {50,200}, K ∈ {300..3000}.

**Phase 5 helper (h_codec, finished 17:00):** C++ closed-loop codec, integer-only decoder, CPU = GPU byte-exact on
11,211 SCOPe + 150k AFDB entries. delta 0.37 beam 8: 1.788 B/res at L=268 including aa, names, offsets and a 128 B
index; ROC5 vs stock on TEST -0.0004/-0.0017/-0.0007. Search-from-store time gate not met (featurising a 1000-pair
shortlist per query ≈ 4× search time, estimate). Verified by me: re-evaluated hc_d0.37_b8.tsv on TEST = 0.882/0.616/0.179, matches. Details `h_codec/RESULTS.md`.

### 17:35 phase 3 (CSLS in the engine; p3_csls done; all 11,211 queries, harness metric; TEST/DEV pending zeval)
Stage 1 = t0 + 0.5 z3 − a·r_t (r_t = mean of the 50 (or 200) largest DB-internal similarities), gate 35, tm-fast1:
| K | a, k | wall s (ms/q) | ROC5 | sens@FDR1/5/10 |
|---|---|---|---|---|
| 300 | 0.5, 50 | 22.8 (2.0) | 0.898/0.634/0.225 | 0.217/0.398/0.453 |
| 500 | 0.5, 50 | 30.1 (2.7) | 0.908/0.657/0.234 | 0.221/0.408/0.467 |
| 1000 | 0.25, 50 | 47.9 | 0.915/0.674/0.237 | |
| 1000 | 0.5, 50 | 46.4 (4.1) | 0.917/0.679/0.240 | 0.223/0.414/0.477 |
| 1000 | 0.5, 200 | 46.7 | 0.917/0.680/0.240 | |
| 1000 | 1.0, 50 | 43.0 | 0.915/0.677/0.236 | |
| 2000 | 0.5, 50 | 76.3 (6.8) | 0.922/0.689/0.240 | 0.224/0.413/0.479 |
Stock 0p default: 110 s (9.8 ms/q), 0.887/0.622/0.204, sens 0.221/0.394/0.452. Query vectors precomputed in all runs.
Queued: p4_pool_gate (K 3000/5000 × T 35–60; aa 0 variants), p8_timing_reps, p3_s1_scan_timing, p3_cath.

### 17:40 phase 6 first look (`phase6/calib.py`, isotonic P(TP|score) fitted on DEV queries, checked on TEST)
Run fe3_all_k1000_sx0.5_cs0.5k50_g35_tmf; pooled hits, TP = same superfamily, FP = other fold. Reported vs observed
FDR on TEST at the 1 / 5 / 10 % thresholds: raw score 0.010/0.0063, 0.050/0.031, 0.100/0.060 (ratio 0.6);
score/sqrt(min L): 0.010/0.0087, 0.050/0.043, 0.100/0.083 (ratio 0.83–0.87, **within the 1.5 gate**) and it finds
more TPs at every FDR (93k vs 55k TP at 1 %): the normalised score is the better pooled score. Preliminary.

### 17:50 Cα-only check for the 3Di vector (`phase1/ca3di/`)
Foldseek `createdb` on Cα-only PDBs written from zerop's set.coords.bin (Foldseek reconstructs the backbone):
3Di agrees with the full-backbone 3Di at 89.0 % of residues. TEST recall@1000 (SCOPe only, sum0.5 + CSLS):
full-backbone 0.971/0.886/0.765; Cα-only with model refit on Cα DEV 0.971/0.884/0.762; Cα-only with the
full-backbone model 0.971/0.883/0.761. → the whole pipeline (store, Stage 1, rescoring) can run from Cα only
(lossy codec stores Cα). Decision: keep the 3Di vector; derive 3Di from (decoded) Cα via Foldseek's reconstruction at
build time; port the 3Di-vector computation to C++ for phase 7 (open).

### 18:00 CATH S40 with our engine (held out: nothing was tuned on CATH; 3Di model from SCOPe DEV; q1000 panel)
Exclusive ROC5 S35/H/T with 95 % topology-bootstrap CI; wall per query includes DB load, query vectors precomputed
(`phase2/cath_runs/`, evaluator `h_cath/scripts/zeval.py`):
| run | ms/q (A40) | S35/H/T | paired H, T vs 0p K=1000 default |
|---|---|---|---|
| 0p K=1000 (helper, upstream) | 9.4 | 0.990/0.652/0.121 | — |
| 0p exhaustive (helper) | 140.3 | 0.990/0.731/0.149 | |
| Foldseek exhaustive 3Di+AA (helper) | | 0.680 H / 0.111 T | |
| ours K=500 sx+CSLS g35 tmf | 3.5 | 0.990/0.681/0.136 | +0.029 [0.017,0.045], +0.015 [0.003,0.030] |
| ours K=1000 sx+CSLS g35 tmf | 5.0 | 0.990/0.708/0.147 | +0.055 [0.045,0.066], +0.026 [0.016,0.041] |
| ours K=2000 sx+CSLS g35 tmf | 7.4 | 0.990/0.724/0.150 | +0.071 [0.057,0.083], +0.029 [0.019,0.044] |
K=2000 vs 0p exhaustive: H −0.007 [−0.016, +0.002], T +0.001 [−0.005, +0.008] at 1/19 of the time.
K=1000 vs Foldseek exhaustive 3Di+AA: H +0.028 [0.011, 0.049], T +0.036 [0.023, 0.054].
Stock-Stage-1 gate alone (K=1000 T=35 tmf): 5.8 ms, 0.654/0.121 (= stock).
C++ port of the 3Di vector (`cpp/zerop_z3.cpp`, `bin_fe/zerop_z3_v1`): matches Python (cos ≥ 0.9997, int8 rounding
order), 11,211 SCOPe entries in 0.82 s on 16 threads (≈1.0 ms/entry single-thread; vectorisation pending).

### 18:10 phase 7 prototype
`scripts/zerop_fe.py build FSDB OUTDIR` (compact store + 0PDBv4 DB via zerop_compact, w·z3 via zerop_z3, CSLS r_t;
SCOPe40: 12.7 s on 16 threads) and `search QUERY_FSDB OUTDIR HITS --mode fast|default|sensitive` (K 500/1000/2000,
gate 35, tm-fast1, CSLS 0.5). End-to-end test queued (p7_tool_test → `phase7/tool_*.eval.txt`). Note: this DB is
built from Foldseek's Cα (cos ≥ 0.995 to the prep vectors), so numbers can differ slightly from the stock-DB runs.
Phase 1c (AFDB-homolog contamination of shortlists, TM ≥ 0.5 with 0p alignment) queued (p1c_contam).

### 18:20 TEST/DEV-fold numbers for the headline runs (`bin/zfast.py`, vectorised evaluator, equals zeval.py:
K500 sx+CSLS TEST 0.904/0.652/0.212 both ways). 11,202 set, exclusive ROC5 fam/sf/fold; CIs come with zeval_runs.
| run | ms/q | TEST | DEV |
|---|---|---|---|
| 0p K=1000 (+seq) | 9.8 | 0.883/0.618/0.180 | 0.899/0.632/0.261 |
| 0p exhaustive (+seq) | 62 | 0.919/0.681/0.209 | 0.932/0.712/0.297 |
| 0p exhaustive (structure only) | 66 | 0.911/0.670/0.208 | 0.923/0.702/0.294 |
| ours K=500 sx+CSLS | 2.7 | 0.904/0.652/0.212 | 0.919/0.672/0.287 |
| ours K=1000 sx+CSLS | 4.1 | 0.914/0.673/0.216 | 0.925/0.696/0.296 |
| ours K=2000 sx+CSLS | 6.8 | 0.919/0.681/0.215 | 0.930/0.712/0.298 |
| ours K=3000 sx+CSLS | 9.1 | 0.920/0.682/0.214 | 0.931/0.713/0.298 |
TEST fold-level ROC5 is much lower than DEV (fold composition differs); the all-query target 0.245 corresponds to
neither split. Phase 4 decisions will be made on DEV and reported on TEST.

### 18:25 phase 4c: 3Di cosine in the final score (DEV-chosen b = 0.5; TEST +0.009 fold, others equal)
log s + 0.5 cos(z3) on the K=2000 list: DEV 0.930/0.712/0.306 (base 0.930/0.712/0.298), TEST 0.920/0.683/0.225
(base 0.919/0.681/0.215). Simple re-weightings of SW/lDDT/TM/length are all worse on DEV. Engine flag
`--final-z3` (v5), runs queued (p4_finalz3). Phase 1b at 5 M: t0 recall collapses (sf@1000 0.302, @5000 0.440).

### 18:25 phase 6 gate (preliminary) met — `research/master/phase6/RESULTS.md`
Isotonic P(TP | score/sqrt(min L)) fitted on SCOPe DEV; observed FDR at claimed 1/5/10 %: SCOPe TEST 0.87/4.33/8.27 %,
CATH q1000 1.01/4.22/6.93 % (ratio 0.69–1.01, gate ≤ 1.5×).
### 18:20 TEST-fold headline table with CIs: `zerop_master/paper_tables/scope_test_headline.md` (paper Table 1b).
K=1000 ours vs 0p K=1000: +0.031 [0.022,0.041] / +0.055 [0.044,0.067] / +0.036 [0.014,0.067];
K=2000 ours vs 0p exhaustive: −0.000 / −0.000 / +0.007 [0.000, 0.015].

### 18:45 second CPU lane
Moved p4b_norm, p4a_fuse, zeval_runs_1/2, hc_afdb_train100k to `zerop_cpu2` (independent of Foldseek). They start with a
guard that waits while `/dev/shm/zerop_master/TIMED_CPU` exists; the timed CPU job p8_cpu16_ours (zerop_cpu) waits for
lane 2 to be idle and creates that marker. Foldseek repeat 2 (exh_3di, einf) may overlap lane-2 jobs (≤ 16 threads
on a 192-core host): repeat 1 is the clean timing; repeat 2 is marked "concurrent" in the paper. Threads: ≤ 16 + 16.

### 18:55 CPU policy (owner): ≤ 50 cores per project at nice 10
Queue runners run at nice 10; anything outside the queues gets `nice -n 10`. My lanes: ≤ 16 + 16 threads.
16-thread CPU timings: p8_cpu16_ours now logs load average every minute to `phase8/runs/machine_load.txt`; Foldseek
SCOPe timings were taken without a load log (repeat 1 at about 15:00, before lane 2 existed). Final CPU timings
(0p CPU, ours CPU, Foldseek) are to be repeated when the machine is quiet, with the load recorded.
FoldFusion lead may copy and run `phase0/afdb/` sampler (read-only use; fine).

### 19:10 phase 4 gate in emulation; fusion rejected; DEV CSLS check
- log s + 0.5 cos(z3) (b from DEV), all queries: K2000 0.923/0.692/0.249 at 6.8 ms (target 0.920/0.680/0.245 at
  ≤ 9.8 ms): met in emulation; engine confirmation = p4_finalz3 (queued, GPU).
- Logistic fusion loses superfamily on DEV (−0.013): not adopted. Length normalisation lowers DEV ROC5: ranking
  keeps raw score; normalised score only for calibration.
- CSLS a on DEV only: 0.5 and 1.0 tie (0.639 vs 0.640 mean); 0.5 frozen.
- Phase 6 per-mode calibration (K500/1000/2000): all within gate. Phase 7: `--calibrate` columns, 8 unit tests pass.

### 19:45 watchdog: GPU idle during phase-1 recall evaluation
`scale_recall.py` recall() was a per-query Python loop (≈ 2 cores, GPU idle). Replaced by a vectorised version
(chunked label gathers + cumsum), verified equal to the old one on synthetic data (all budgets, all levels); the
queued jobs (p1c_contam dumps, p1d_twolevel, p1b_big_budgets) use it, so their GPU-lane time is now the GPU scan
plus vector loading/fitting. The running p1b_scale_recall_3 keeps the old code (near the end: 7.5 M + clusters).
New: `two_level()` in scale_recall.py (phase-1 fallback: coarse 64/128 B codes over all entries, rerank top 0.1 %
with the full vectors), queued as p1d_twolevel. Backup of the previous script: `phase1/scale_recall.py.bak_1930`.

### 20:00 phase 1c first result: contamination does NOT explain the recall drop
t0 @ 0.5 M, 300 TEST queries, all shortlisted pairs aligned + 3D-rescored by 0p: only 9.3 % of AFDB entries in the
top 1000 have TM ≥ 0.5 (normalised by the shorter chain; 5.4 % at TM ≥ 0.6). Removing them from the ranking moves
superfamily recall@1000 from 0.492 to 0.498 (family 0.740 → 0.744, fold 0.194 → 0.202). The AFDB entries that push
SCOPe positives out are non-homologs of ordinary length (median 242 vs 193 for all AFDB; long/short entries are not
over-represented). So the Stage-1 vectors truly lose positives at scale; the gate cannot be rescued by relabelling.
Remaining: same for sum0.5+CSLS and at 7.5 M (running), budgets up to 50k (queued), two-level index (queued).

### 20:15 PHASE 1 GATE: FAILED (decision; details research/master/phase1/RESULTS.md)
- No design reaches plain-SCOPe t0 recall (0.924/0.773/0.583 @1000) at 5 M, at any budget ≤ 5000, at any size:
  best ≤ 128 B (PCA-128 int8 + CSLS) 0.730/0.409/0.152 @1000, 0.837/0.592/0.336 @5000.
- Contamination accounted for: 9-13 % AFDB homologs in top 1000 at 0.5 M (≤ +0.02 recall when removed), 28 % at 7.5 M for t0 (sf @1000 0.287 → 0.326).
- 54 M extrapolation (linear in log N): superfamily @1000 ≈ 0.18 (ours) / 0.11 (t0).
- Ours > 0p's t0 at every N (sf @1000 +0.11..+0.15); end to end at 0.5 M, final top 100: 0.750/0.447/0.077 vs 0.678/0.378/0.056.
- Plan adaptation: two-level index (64 B codes in RAM + full vectors on disk; p1d_twolevel measures it); scale
  claims relative to 0p/Foldseek on the same distractors (p8_fs_scale); bigger shortlist as sensitive mode at
  scale (p1b_big_budgets); next research step = learned Stage-1 embedding. Multi-vector not tested (cannot raise
  the labelled-positive metric by construction; argument in RESULTS).
- Phases 2-8 continue on SCOPe40/CATH, where Stage 1 is not the limit.

### 20:25 learned (supervised linear) Stage-1 metric: first try
`phase1/wccn.py`, `wccn_cv.py`: within-superfamily covariance normalisation of [t0, √0.5 z3] fitted on DEV domains,
λ = 0.1 chosen by 2-fold CV over DEV folds (DEV CV recall@1000 with CSLS 0.985/0.938/0.878 vs 0.973/0.898/0.839
without WCCN). TEST, plain SCOPe, recall@1000 with CSLS: 0.982/0.912/0.809 vs 0.971/0.886/0.765 (+0.026 sf,
+0.044 fold). Scale test queued (p1e_wccn: 0-7.5 M, full precision and 64 B ITQ). Engine integration would need a
flag to replace the t0 term by the transformed 768-D vector (not yet).

### Note on timestamps (written 18:47 UTC)
Section headers from "18:55 CPU policy" to "20:25 learned metric" and the status table "(20:30)" carry wrong clock
times (my estimate drifted); all of that work happened between 18:15 and 18:47 UTC. Order of entries is correct.
From here on times come from `date`.

### 18:46 Foldseek at 0.5 M (p8_fs_scale): final top-100 recall 0.547/0.215/0.010 vs ours 0.750/0.447/0.077, 0p 0.678/0.378/0.056 (same 300 TEST queries); 37 ms/query on 16 threads.


### 18:53 Phase 1 kept open as the main problem (coordinator); finding and claim change
- **Finding:** 0p's published prefilter (t0 cosine, K = 1000) loses most superfamily recall at AFDB scale: TEST
  superfamily recall@1000 0.773 (SCOPe only) → 0.487 at 0.5 M → 0.302 at 5 M → 0.270 at 7.5 M; with the AFDB
  homologs removed (contamination control) 0.498 at 0.5 M and 0.326 at 7.5 M. Ours: 0.886 → 0.641 → 0.415.
- **Claim changes** from "equal recall at scale" to "best recall per millisecond at scale" (ours > 0p > Foldseek
  at 0.5 M on the same 300 queries, Foldseek at 37 ms/query).
- Queued, in GPU order: p1b_4 (7.5 M + clusters), p1i_traindata (AFDB-only TM-labelled pairs: 4,000 queries x
  ~1,000 candidates from entries outside the 5 M evaluation subset), p1j_mlp (non-linear map, contrastive loss,
  manual backprop gradient-checked to 2e-8; recall at 0 / 0.5 / 5 M), p1e_wccn, p8_scale_engine (timed engine at
  0.5 M), p1f_middle (vector top 50k/10k → int8 SW over all → top 1000 → rescoring; recall + DP cells/s),
  p1g_truth (exhaustive 0p over 0.5 M for 300 queries → TM ≥ 0.5 truth). CPU: p1h_multivec (3Di windows 120/60,
  max-pooled), p8_fs_scale (Foldseek 0.5 M exhaustive + 7.5 M default).
- Multi-vector: my earlier "cannot help by construction" was too strong (AFDB multi-domain targets and the
  structure-truth metric can gain); it is now tested (p1h) on both metrics.

### 18:57 p1c done: at 7.5 M, 28 % (t0) / 36 % (ours) of AFDB entries in the top 1000 are homologs; with them removed superfamily recall@1000 is 0.326 (0p) vs 0.454 (ours).

### 18:58 end to end at 7.5 M (final_all): final top-100 superfamily label recall ≈ 0.17 for both 0p and ours (top 1000: 0.287 vs 0.393 at K=1000). After alignment, AFDB homologs (28-36 % of the shortlist) legitimately outrank labelled SCOPe positives in the top 100, so the label metric saturates; the structure-truth metric (p1g, 0.5 M) is needed to compare there.

### 19:06 directions (2) and (3), first results
- (3) multi-vector (3Di windows 120/60, max-pooled; t0 global), 300 TEST queries, 0.5 M, SCOPe labels, recall
  @100/@1000: global 0.709/0.856 fam, 0.395/0.648 sf, 0.065/0.313 fold; multi 0.682/0.840, 0.376/0.613, 0.056/0.279.
  Worse on the label metric (as argued); structure-truth metric pending (truth_eval after p1g).
- (2) MLP v1 (PCA-256 start, AFDB-only TM labels: 4,000 queries, 4.0 M pairs, 296 k positives): held-out AFDB
  contrastive loss 2.20 (best epoch 3) vs 5.55 for the plain summed vector, but it transfers badly to SCOPe labels:
  plain SCOPe TEST recall@1000 0.695/0.547/0.510 (summed vector 0.960/0.854/0.698); 0.5 M with CSLS
  0.729/0.482/0.341 vs 0.873/0.641/0.355; adding its cosine to the summed vector does not help on DEV (β = 0.25:
  0.974/0.895/0.831 vs 0.973/0.898/0.839). It learned "TM ≥ 0.5" (fold-like) similarity and overfits 4,000 queries.
  v2 queued (p1j2): residual map starting exactly at the summed vector, weight decay, early stopping; dumps for the
  structure-truth comparison, where a TM-trained map should be judged.
- MLP v1 at 5 M with CSLS, recall@1000: 0.630/0.333/0.168 vs summed vector 0.758/0.415/0.125: worse on family/superfamily, better on fold (+0.043); fold-level gain is consistent with the TM ≥ 0.5 training target.

### 19:16 (date) MLP v2, Foldseek at scale, timed CPU job fix
- MLP v2 (residual, identity init, H 512, wd 1e-4; best AFDB-val epoch 3, val 2.14 vs 5.55 plain): plain SCOPe TEST
  recall@1000 0.785/0.590/0.466 (summed+CSLS 0.971/0.886/0.765); 0.5 M 0.696/0.418/0.237 (vs 0.873/0.641/0.355).
  Even starting at the identity it drifts away within 3 epochs; AFDB validation loss is not a usable selection rule
  for SCOPe-label recall. v3 queued (p1j3): lr 3e-4, wd 1e-3, epoch chosen on SCOPe DEV superfamily recall@1000
  (DEV labels for selection only; training labels stay AFDB-only; TEST untouched); 0, 0.5 M, 5 M.
- Foldseek d609cff on the same 300 TEST queries and the same distractors (measured; recall of SCOPe positives in the
  final list @100/@300/@1000, 16 threads, load ~40-48 on the shared machine):
  0.5 M default: fam 0.547/0.631/0.668, sf 0.215/0.309/0.336, fold 0.010/0.024/0.050; 11.2 s wall (37 ms/query).
  0.5 M exhaustive: fam 0.627/0.779/0.889, sf 0.274/0.446/0.624, fold 0.013/0.049/0.140; 820 s (2.7 s/query).
  7.5 M default: fam 0.205/0.326/0.408, sf 0.056/0.088/0.143, fold 0.000/0.001/0.002; 109 s (364 ms/query).
  Ours end to end at 0.5 M, final top 100: 0.750/0.447/0.077 (vs Foldseek exhaustive top 100 0.627/0.274/0.013).
  Queued p8_fs_scale_big (cpu2): Foldseek 7.5 M with --max-seqs 1000 and exhaustive.
- p8_cpu16_ours failed at once: the upstream binary needs --gate-enable with --gate-thresh. Fixed, requeued as
  p8_cpu16_ours2 (running, TIMED_CPU set, load logged).

### 19:27 (date) CPU 16-thread timing of our pipeline (phase 8)
- ours K500/K1000/K2000: 4.8 / 7.9 / 13.0 ms per query (incl. 6.74 s Stage 1), TEST ROC5 0.904/0.652/0.212,
  0.914/0.673/0.216, 0.919/0.681/0.215; stock 0p K1000 15.1 ms, 0.883/0.618/0.180. Load 27.6-50.5 / 192 cores
  (shared). Quiet-machine repeat still owed. Written to research/master/phase8/RESULTS.md.
- Queued p1h_multivec_5M (zerop_cpu; multivec.py now takes MV_N and transforms windows in chunks of 200k, since
  the 8000-D raw features of ~15 M windows would need ~480 GB).
- 19:29 (date) Foldseek 7.5 M with --max-seqs 1000 gives exactly the default result (Foldseek's default max-seqs is
  already 1000, i.e. the same prefilter budget as our K1000): a duplicate, kept only as a check; exhaustive 7.5 M
  running. Paper: Tables 8 (CPU 16 threads) and 9 (end to end at 0.5 M / 7.5 M vs 0p and Foldseek) added from
  phase8/paper_rows (phase8/paper_rows_scale.py); make_paper.sh builds without errors.

### 20:02 (date) borrowed GPUs 0-3 (owner decision, until 2026-12-16 06:00 UTC; lanes zerop_x0..x3)
- Spread the independent GPU jobs: x0 p1f_middle -> p1k_ungapped -> p1b_big_budgets (p1k needs p1f's dumps: same lane);
  x1 p1g_truth -> p1e_wccn -> p1k2_ungapped_75M (new); x2 p1j3_mlpdev -> p2_map_cath -> p2_wccn_engine -> p1d_twolevel;
  x3 p4_pool_gate (running) -> p1j4_mlp40k (new: 40,000 AFDB training queries, v4 identity / v5 PCA start, DEV-chosen
  epoch) -> p3_w1. GPU 6 keeps every timing job (p8_scale_engine, p8_timing_reps, p3_s1_scan_timing, p5_expand_speed,
  p5_shortlist_desc, p4_finalz3, p7_tool_test) and the running p1b_scale_recall_4.
- Checks: no job hard-codes a GPU (all use cupy/CUDA default device); jobs that wrote the same runs JSON are on the same
  lane or now write their own JSON; the 0.5 M expanded DB (p8s_500000, needed by p1f, p1g, p8_scale_engine) is built
  once under flock by jobs/p8s_build.sh (scale_engine.py SE_BUILD_ONLY=1, no timings off GPU 6). Lane jobs run with
  4 BLAS threads (CPU budget 50 cores: Foldseek 16 + multivec 16 + GPU jobs).
- Stopped my Foldseek 7.5 M exhaustive run (-e inf): its output would have been ~100 GB on the RAM disk (0.5 M -e inf
  wrote 7 GB). Requeued as p8_fs_exh_75M with -e 10 (Foldseek's default E-value; recall @1000 can only be lower or
  equal than with -e inf). Freed 9 GB of finished Foldseek files. /dev/shm/zerop_master: 101 GB.
- traindata.py takes TD_NQ (queries) with its own qdb/cands/hits names; multivec.py chunked (see above).

### 20:09 (date) direction 1, middle stage (p1f, lane x0), 300 TEST queries, 0.5 M AFDB; final recall @100/@300/@1000
- vector top K1 -> 0p int8 SW (stock flags) over all K1 -> top 1000 by SW -> 3D rescoring:
  ours K1 10k: fam 0.739/0.845/0.908, sf 0.413/0.589/0.715, fold 0.051/0.156/0.335
  ours K1 50k: fam 0.721/0.843/0.908, sf 0.369/0.560/0.692, fold 0.035/0.114/0.266
  0p-t0 K1 10k: fam 0.732/0.815/0.859, sf 0.418/0.566/0.664; 0p-t0 K1 50k: sf 0.390/0.567/0.688
  reference, plain K1000 shortlist: ours sf 0.447/0.580/0.648, 0p-t0 sf 0.378/0.463/0.492.
- So the middle stage gains at depth (ours sf @1000 +0.067 with 10k; 0p-t0 +0.17) but loses a little at @100, and
  50k is worse than 10k: raw SW over many candidates promotes long AFDB entries (vector recall at 50k is sf 0.954,
  but SW keeps only 0.692 in its top 1000).
- Throughput (measured, A40 on lane x0): stage-2 int8 SW 41-42 GCUPS; per query 25 ms at K1 10k, 128 ms at 50k
  (0.97e9 / 4.7e9 DP cells per query). The cost per query depends on K1, not on N; at 54 M the question is only how
  much vector recall at K1 is left (extrapolation after p1k/p1k2 give 5 M / 7.5 M dumps).
- Queued p1f2_middle_variants (x0, before p1b_big_budgets): middle-score variants fixed in advance (vector order, raw
  SW, SW/sqrt(min L), reciprocal-rank fusion of vector and SW ranks, same with normalised SW), chosen on 300 DEV
  queries, reported on TEST. scale_recall.py got --split dev for the DEV dumps (separate JSON / dump prefix).

### 20:11 (date) results: engine at 0.5 M (GPU 6), MLP v3, p1b 7.5 M + clusters
- p8_scale_engine (GPU 6, 300 TEST queries vs 0.5 M AFDB expanded DB, K1000, 3 repeats, wall incl. DB load):
  ours 24.2/22.2/23.2 ms per query (internal 21.3/20.4/21.4; stage 1 1.8-2.4 ms, stage 3 2.0 s total), 0p-t0
  35.1/33.2/40.7 ms (internal 32.2/31.4/37.8; stage 3 5.2 s). Ours is ~1.5x faster at 0.5 M (gate + tm-fast1).
- MLP v3 (identity start, lr 3e-4, wd 1e-3, DEV-selected): DEV superfamily recall@1000 falls from 0.829 (start) to
  0.583 after one epoch and never returns; the selection did not include the start map (fixed in train_mlp.py: the
  start map is now candidate "epoch -1"). TEST recall@1000 vs summed+CSLS: plain SCOPe 0.925/0.779/0.633 vs
  0.971/0.884/0.771; 0.5 M 0.868/0.638/0.374 vs 0.873/0.641/0.355; 5 M 0.765/0.433/0.142 vs 0.758/0.415/0.125.
  So the AFDB-trained map hurts on plain SCOPe but is slightly better at 5 M on all three levels (+0.007/+0.018/
  +0.017): it learns to push AFDB non-homologs down. Queued fusion (score = cos_sum + beta cos_learned, beta chosen on
  DEV at 0.5 M): p1j5_mlpcat (v3, lane x2) and in p1j4 (v4 from 40k queries, lr now 1e-4; v5 lr 3e-4; lane x3).
- p1b at 7.5 M: sum+CSLS recall@300/1000/2000/5000 sf 0.249/0.372/0.450/0.552 (budgets 300..5000); AFDB cluster
  representatives (1.6 M): sf 0.449/0.565/0.632/0.723. Extrapolation to 54 M unchanged (sf @1000 ≈ 0.18).
- 20:11 (date) p2_map_cath (held-out CATH q1000, maps fitted without CATH): WCCN Stage 1 (fitted on SCOPe DEV) vs our
  sum+CSLS, paired topology bootstrap: K1000 Homology ROC5 0.721 vs 0.708, +0.013 [0.007, 0.019], Topology +0.006
  [0.001, 0.012]; K2000 Homology 0.731 vs 0.724, +0.007 [0.004, 0.012], Topology +0.003 [-0.001, ...]. The SCOPe-DEV
  WCCN transfers to CATH (a positive held-out result). MLP v1 (AFDB-only) on CATH: Homology -0.167, rejected.
  Next for WCCN: scale recall (p1e, x1) and SCOPe TEST engine runs (p2_wccn_engine, x2, running).
- 20:13 (date) p5_shortlist_desc: decode + descriptors from the compact store per query = 41 ms (SCOPe) / 45 ms (AFDB) at
  K1000, bitwise-equal; ~10x over budget (estimate was 11 ms). Compact store = storage format; search on expanded
  store. phase5 RESULTS section 11.
- p1h_multivec_5M: 5 M, recall @100/300/1000/5000, sf global 0.217/0.320/0.433/0.595 vs multi 0.204/0.303/0.415/0.567;
  worse at 5 M as at 0.5 M (label metric). Structure-truth comparison at 0.5 M in truth_eval (after p1g).

### 20:22 (date) direction 4: two truths at 0.5 M (p1g dense 0p truth + phase1/truth_eval.py), 300 TEST queries
- Structure truth = union of TM >= 0.5 pairs (exhaustive 0p over SCOPe; exhaustive 0p over the 0.5 M subset with the SW
  top 3000 per query 3D-rescored; every pair aligned by any evaluated pipeline). Mean 947 true targets per query, 873
  of them AFDB. Caveat: 294/300 queries still have TM >= 0.5 hits in SW ranks 2501-3000 (mean 76), so the dense truth is
  truncated and SW-ranked methods are favoured; precision@100 is the safer column. Dense run: 150 M pairs, 41.7 GCUPS,
  876 s (GPU 1 lane).
- (label sf recall @100 / @1000 | structure recall @100 / @1000 | structure precision@100)
  0p t0 K1000 + alignment     0.378 / 0.492 | 0.082 / 0.117 | 0.478
  ours K1000 + alignment      0.447 / 0.648 | 0.106 / 0.160 | 0.578
  middle SW ours K1 10k       0.413 / 0.715 | 0.137 / 0.251 | 0.684
  middle SW ours K1 50k       0.369 / 0.692 | 0.157 / 0.314 | 0.739
  middle SW t0 K1 50k         0.390 / 0.688 | 0.147 / 0.278 | 0.706
  ungapped ours 50k (no 3D)   0.214 / 0.443 | 0.102 / 0.241 | 0.503
  multi-vector (0.5 M)        0.376 / 0.613 | 0.064 / 0.158 | 0.365  (global 0.395/0.648 | 0.067/0.160 | 0.374)
  MLP v1 / v2 Stage 1         0.262 / 0.443 | 0.046 / 0.107 | 0.284 ; 0.272 / 0.425 | 0.052 / 0.117 | 0.308
  Foldseek default            0.216 / 0.336 | 0.013 / 0.019 | 0.058
- The two truths disagree exactly where the coordinator expected: the 50k middle stage looks worse than 10k on SCOPe
  labels but is the best on structure truth (precision@100 0.739 vs 0.578 for the K1000 pipeline, recall@1000 doubled).
  The "loss" at 50k is AFDB homologs that SCOPe labels count as misses. Multi-vector and the MLPs lose on both truths:
  dropped. Ungapped diagonal scoring (2-8 ms/query, 230-320 G cells/s) alone is worse than the vector on SCOPe labels
  and below SW on structure truth; it stays only as a candidate inside a fusion.

### 20:24 (date) found: hard-coded GPU 6 in bin/run.py (and h_cath/scripts/run_cath.py)
- run.py (used by jobs/runjob.sh) set CUDA_VISIBLE_DEVICES="6" for the engine, so runjob jobs moved to borrowed lanes
  (p2_wccn_engine on x2, p4_pool_gate on x3) ran their engine on GPU 6, next to the GPU-6 jobs. My check at 20:00 only
  grepped the job scripts, not the helpers they call. No other GPU was touched (it only concentrated work on GPU 6),
  but timings taken 20:00-20:25 on GPU 6 were on a shared GPU: p8_scale_engine (0.5 M engine), p5_shortlist_desc,
  p7_tool_test (tool search ran at 20.6 GCUPS vs 41 in the headline run: 8.2 ms/query instead of 4.1), p4_finalz3.
  Accuracy numbers are unaffected. Fixed both helpers to use the CUDA_VISIBLE_DEVICES the queue sets (default 6).
  Queued p8_retime_unshared (GPU 6): engine at 0.5 M, shortlist decode, tool timing; old records go to */shared_gpu6/.
  The 0.5 M engine numbers and phase 5 section 11 above are marked provisional until then.
- p7_tool_test accuracy: the tool reproduces the headline exactly (default: TEST 0.914/0.673/0.216; fast 0.904/0.652/
  0.212; sensitive 0.919/0.681/0.215). The end-to-end pytest failed on a wrong assertion (expects the self hit first,
  but the engine excludes self hits by design, as in the benchmark): test to be fixed.
- 20:30 (date) p4_finalz3 engine (v5 --final-z3 1.0): all queries K1000 0.917/0.680/0.247 (4.26 ms), K2000 0.923/0.691/0.248
  (6.76 ms), K3000 0.924/0.693/0.249; reproduces the emulation within 0.001. Phase 4 gate MET (K2000, below stock 9.8 ms).
  TEST: K1000 0.915/0.674/0.224, K2000 0.920/0.683/0.225. Stage 2 ran at 41 GCUPS: timings unaffected by sharing.
  ≤ 4 ms at target accuracy not met (K1000 family 0.917 < 0.920).
- 20:31 (date) p1k: vector recall at large budgets (TEST, sf @1000/5k/10k/20k/50k): ours 0.5 M 0.641/0.796/0.857/0.906/0.954,
  5 M 0.415/0.593/0.664/0.728/0.810; t0 5 M 0.302/0.440/0.501/0.568/0.665. Linear in log10 N (2 points, rough) to 54 M:
  ours @50k ≈ 0.66, @10k ≈ 0.47 (vs @1000 ≈ 0.18). So a middle stage over the vector top 50k keeps most positives in
  the pool at AFDB scale; its cost is fixed per query (SW 128 ms at 50k, 25 ms at 10k on one A40), the open problem is
  ranking inside the pool (p1f2 variants). Ungapped at 5 M over 50k: sf @1000 0.291 vs vector 0.433 (worse, as at 0.5 M).
- 20:37 (date) p4_pool_gate: K3000/5000 x T 35-60 add nothing over K2000/T35; stricter gates lose accuracy (phase4 RESULTS).
- Foldseek exhaustive 0.5 M list regenerated (top 1000/query). Two-truths: Foldseek exh SCOPe sf 0.276/0.624, structure
  0.016/0.033, precision@100 0.063 — implausibly low. Check: Foldseek's top AFDB hit for d1zela2 (Foldseek TM 0.88) is not
  in the dense 0p truth (SW top 3000 only). So the structure truth is biased toward 0p-SW-ranked lists, more than the
  truncation diagnostic suggested. Fixes queued: p1g2_align_fs (x3; 0p-align Foldseek's top-1000 lists, add their
  TM >= 0.5 pairs to the union truth) and p1g3_truth10k (x2; SW top 10,000 per query rescored). The structure-truth
  columns in phase1 RESULTS 1d are provisional until then (the SCOPe-label columns are final).

### 20:41 (date) direction 1: middle-score variants (p1f2), chosen on DEV, reported on TEST (0.5 M, 300 + 300 queries)
- DEV (ours, sf recall@1000 of the final list): K1 10k vec 0.593, sw 0.751, swn 0.761, rrf 0.745, rrfn 0.755; K1 50k
  sw 0.750, swn 0.763, rrf 0.748, rrfn 0.757. Choice (criterion sf @1000, as for the phase-1 gate): swn = SW/sqrt(min L);
  K1 = 10k (ties 50k on DEV at 1/5 of the cost).
- TEST, ours, K1 10k, swn: final @100/300/1000 fam 0.741/0.849/0.914, sf 0.418/0.597/0.737, fold 0.052/0.160/0.375
  (plain K1000 pipeline: 0.750/0.820/0.856, 0.447/0.580/0.648, 0.077/0.182/0.314; raw-SW middle 0.715 sf @1000).
  So +0.089 sf and +0.061 fold @1000, -0.029 sf @100 (the extra AFDB entries rank above SCOPe positives after 3D
  rescoring). 0p t0 with the same middle stage: sf 0.418/0.574/0.676.
- Cost (measured, one A40): SW over 10k candidates 25 ms/query + rescoring of 1000 + vector scan. Not inside 4 ms; at
  AFDB scale this is the "sensitive" mode, ~10x cheaper than Foldseek exhaustive (2.7 s/query at 0.5 M on 16 CPU threads).
- 20:43 (date) p8_timing_reps (GPU 6 unshared, 41 GCUPS): engine ms/query, 3 repeats: K500 2.72/2.67/2.68, K1000 4.19/4.15/4.15,
  K2000 6.77/6.76/6.76 (v3, no final-z3; v5 final-z3 K1000 4.26, K2000 6.76). Stable to ±1 %.
- 20:46 (date) p3_s1_scan_timing failed (cupy argpartition = full argsort, OOM at batch 2048). Before failing it measured fp16
  768-D scan + argsort top-1000 over 5 M entries: 10.4 ms/query (batch 64), 11.8 (512) — an upper bound dominated by the
  sort. Rerun queued (p3_s1_scan_timing2, GPU 6): GEMM-only lower bound and a threshold top-K (1 % sample + one pass).
- 20:48 (date) p5_expand_speed: 200k AFDB entries expand in 68 s (GPU) / 80 s (16 CPU threads); 54 M ≈ 5 h / 6 h (phase5 RESULTS 12).
- 20:50 (date) Foldseek exhaustive (-e 10) at 7.5 M, 300 TEST queries: sf @100/300/1000 0.070/0.104/0.214, fam 0.237/0.394/0.572,
  fold 0.000/0.001/0.007; 2721 s = 9.1 s/query on 16 threads (load 63). Ours end to end at 7.5 M (K1000): sf 0.174/0.287/0.393.
- p1j5 fusion cos_sum + beta cos_v3: DEV 0.5 M sf@1000 0.627 (beta 0) / 0.630 / 0.632 / 0.636 (beta 0.25/0.5/1.0) -> beta 1.0.
  TEST sf@1000: plain SCOPe 0.886 vs 0.884; 0.5 M 0.650 vs 0.641; 5 M 0.421 vs 0.415 (fam +0.006, fold +0.002). Small,
  consistent gain at no SCOPe cost (one extra 768-D dot product per entry, +1.5 kB/entry). Kept as a candidate; v4 (40k
  training queries) fusion running in p1j4.
- 20:54 (date) Foldseek default at 5 M (same 300 TEST queries): sf @100/300/1000 0.058/0.116/0.166, fam 0.249/0.382/0.451, fold 0.000/0.001/0.003; 80 s = 268 ms/query (16 threads, load 60). Ours at 5 M end to end: p1m5 (x1, queued).
- 20:54 (date) p8_retime_unshared done (GPU 6 alone, 41 GCUPS): 0.5 M engine ours 16.7-16.9 ms vs 0p 21.0-21.8 ms (1.3x, not 1.5x);
  tool fast/default/sensitive 2.78/4.17/6.79 ms with final-z3, all-queries ROC5 0.909/0.659/0.240, 0.918/0.681/0.247,
  0.923/0.692/0.249; shortlist decode K1000 19.3 ms (SCOPe) / 23.0 ms (AFDB), not 41-45. phase5/phase8 RESULTS updated.
- 21:06 (date) p3_s1_scan_timing2 (GPU 6): Stage-1 fp16 768-D scan over 5 M entries, ms/query at batch 64/512/2048: GEMM only
  0.24/0.089/0.076; GEMM + threshold top-K (1 % sample + one counting pass, approximate) 0.36/0.19/0.17. Linear to 54 M:
  ~0.8 ms GEMM, ~1.9 ms with selection, at batch >= 512 (the 54 M fp16 matrix is 83 GB: two A40s, or int8 / 384-D on one).
  The bits part failed (cupy packbits has no axis option); fixed, rerun p3_s1_scan_timing3.
- p1g3 (dense truth, top 10k per query kept): the engine 3D-rescores ~90 % of all pairs (135.7 M of 150 M) in both dense runs;
  only the output was cut at 3000 / 10000. Truth grows to 1684 targets per query (1610 AFDB); 287/300 queries still have
  TM >= 0.5 in the last 500 kept. Ranking of lists unchanged (structure precision@100: middle swn 10k 0.686, ours K1000
  0.578, 0p 0.478, Foldseek exh 0.063). Foldseek's top hit for d1zela2 is still absent (not in 0p's top 10k by final
  score): p1g2 will show 0p's TM for Foldseek's pairs. Queued p1g4 (keep top 50k per query).

### 21:12 (date) WCCN (DEV-fitted linear metric) at scale and in the engine — the best Stage 1 so far
- p1e (TEST recall@1000, sum+CSLS -> WCCN+CSLS): plain SCOPe sf 0.884 -> 0.905; 0.5 M fam/sf/fold 0.873/0.641/0.355 ->
  0.905/0.686/0.388; 2 M sf 0.517 -> 0.554; 5 M 0.758/0.415/0.125 -> 0.789/0.445/0.134; 7.5 M sf 0.372 -> 0.399. Gain at every
  N (+0.03 to +0.045 sf), and on held-out CATH (+0.013 H at K1000). 64 B ITQ codes of the WCCN vector: 5 M sf 0.391.
- p2_wccn_engine (SCOPe TEST ROC5, engine v5): K500 0.915/0.670/0.217 (sum+CSLS K500 0.904/0.652/0.212), K1000 0.920/0.680/0.218
  (0.914/0.673/0.216), K2000 0.921/0.684/0.217. WCCN at K500 (2.7 ms) beats sum+CSLS at K1000 (4.2 ms) on TEST.
- With final-z3 applied offline (phase4/fz_offline.py, same formula as engine v5): K500 all-queries 0.920/0.684/0.247 — but
  "all" includes the DEV queries the metric was fitted on. Queued p2_wccn_xfit (x2): 2-fold cross-fitting (TEST-fitted metric
  for DEV queries) so the all-queries number is fully held out; TEST-only numbers are clean already.
- p3_s1_scan_timing3: 512-bit codes, Hamming + threshold top-K over 5 M: 0.158 / 0.151 ms/query (batch 64 / 512) -> ~1.6 ms at 54 M.
- 21:14 (date) WCCN + final-z3 (offline): all queries K500 0.920/0.684/0.247, K1000 0.924/0.692/0.249, K2000 0.925/0.694/0.250
  (DEV queries in-sample for the metric; cross-fit pending). TEST K500 0.915 [0.898, 0.933] / 0.670 [0.601, 0.739] / 0.222
  [0.173, 0.284]. If the cross-fitted all-queries K500 stays >= 0.920/0.680/0.245, the overall target (≤ 4 ms) is met at ~2.8 ms.
- 21:18 (date) p1m5 done: middle stage at 5 M (TEST, sf@100/300/1000): ours swn 10k 0.174/0.292/0.484 vs ours plain
  0.199/0.330/0.433; 0p t0 plain 0.321, 0p + middle 0.406; Foldseek default 0.166. SW 25 ms/q. Written to phase1 RESULTS.
  Tool: --metric wccn now applies final-z3 after the engine on original z3 vectors (scripts/zerop_fe.py; backup
  scratch/zerop_fe.py.bak_2120); test job p7_tool_wccn queued on GPU 6 after p2_wccn_xfit.
- 21:42 (date) p2_wccn_xfit done (2-fold cross-fitted WCCN, each query scored by a metric not fitted on it), + final-z3 offline:
  all queries K500 0.919/0.679/0.246 (misses 0.920/0.680 by 0.001), K1000 0.923/0.691/0.249, K2000 0.925/0.694/0.250.
  TEST: K500 0.915/0.670/0.222, K1000 0.920/0.681/0.225, K2000 0.921/0.686/0.225 (sum metric K1000 TEST 0.915/0.674/0.223).
  So the in-sample K500 0.920/0.684/0.247 was optimistic by 0.001-0.005. WCCN K1000 engine time on GPU 6 alone (TEST-fit run,
  21:18) 4.07 ms/q internal; tool timing with final-z3 rescoring pending (p7_tool_wccn).
- Note on engine records: wall_s = whole process (start, CUDA context, DB mmap, all stages, TSV write); internal_total_s =
  engine clock from DB open to last TSV byte; ms_per_query = internal_total_s / n_queries (11,211). Tables use ms_per_query
  of runs on GPU 6 alone. The fe5 K1000 WCCN record with wall 79.6 s / 7.08 ms (phase2/runs/fe5_all_k1000_wccn0.1_cs0.5_g35_tmf.json,
  20:12) ran on a borrowed lane (GPU 2) while three other lane jobs loaded the CPUs (stage 3 and the TSV writer are CPU-side);
  it is an accuracy run, not a timing. The same configuration on GPU 6 alone took 45.9 s wall / 4.07 ms (TEST-fit run, 21:18).
- 21:39 stocked lanes for the night (coordinator 21:31): zerop p7_tool_wccn, p5_store_batch; x0 p2_wtm_fit_eval (WCCN fitted on
  AFDB TM>=0.5 pairs only, phase1/fit_wtm.py: scale recall, SCOPe engine, CATH), p1w_wtm_middle; x1 p1w_wccn_5M, p1w_all_75M
  (middle stage for WCCN / ours / 0p at 7.5 M); x2 p1w_wccn_05_curve (WCCN middle at 0.5 M + K1 2k/5k/20k curve points);
  zerop_cpu p8_cpu16_quiet (waits for a quiet machine, TIMED_CPU); zerop_cpu2 p8_fs_curve (Foldseek -s 4 / 9.5 / 9.5+max-seqs 10k at 0.5 M and 7.5 M).
- 21:53 (date) label-free WCCN smoke test (fit_wtm.py, 200k of 2.93 M AFDB TM>=0.5 pairs, lam 0.1; CPU): plain SCOPe40 TEST
  recall@1000 with CSLS: base 0.971/0.886/0.765, DEV-label WCCN 0.982/0.912/0.809, label-free 0.978/0.903/0.782 -> about 2/3
  of the superfamily gain without any SCOPe label. Full fit (all pairs) + scale + engine + CATH queued (x0 p2_wtm_fit_eval).
  Fit spends ~13 min in page faults reading 340k random AFDB rows from the memmap (fine inside the job).
  Foldseek curve at 0.5 M / 7.5 M measured (phase8 RESULTS); default is -s 9.5, max-seqs 10k gives 0.494 sf@1000 at 81 ms (0.5 M).
- 22:01 (date) p5_store_batch: SCOPe store expand on GPU 2.8-3.3 s + default search 47.4 s (4.23 ms/q) -> batch search from
  store +6-7 % time, ROC5 unchanged (phase 5 RESULTS section 13). p7_tool_wccn: accuracy fast/default/sensitive all
  0.920/0.684/0.247, 0.924/0.692/0.249, 0.925/0.694/0.250 (TEST 0.915/0.670/0.222, 0.920/0.681/0.225, 0.921/0.686/0.225),
  engine 2.68/3.99/6.48 ms/q, but the Python final-z3 rescoring added ~65 s per run -> replaced by engine v6
  (cpp/zerop_fe_gpu.cu --final-z3-vecs T Q; bin_fe/zerop_fe_gpu_v6, nvcc -O3 -std=c++17 -arch=sm_86 --cudart shared;
  backup scratch/zerop_fe_gpu.cu.bak_2205); retest p7_tool_wccn2 queued on GPU 6.
  Note: default-mode DEV-fitted WCCN "all" includes DEV queries the metric was fitted on; cross-fitted all = 0.923/0.691/0.249.
- 22:25 (date) coordinator 22:16 items: GPU 6 reps read (tool fast/default/sensitive 2.70/4.08/6.47 ms, spread <= 0.07 ms;
  phase 8 table). Middle stage at 0.5 M on GPU 6 alone: SW 25.6 ms + 3D(1000, ungated) 15.5 ms -> 54 M estimate corrected
  to ~44 ms/q (was ~31). Stage-1 scan MEASURED at 55 M (replicated): bits512 1.65 ms, 128-D 1.44 ms, fp16 768 streamed
  from host 3.33 ms/q (phase 3 RESULTS). Batched shortlist decode (ZC_SL_GROUP): AFDB 23.5 -> 12.3 ms/q (decode 11.1 -> 0.6),
  descriptor kernel now the floor (phase 5 section 14). Paper: Tables 10 (tool modes, final) and 11 (55 M scan) added
  (phase7/paper_rows_tool.py, phase3/paper_rows_scan.py); paper rebuilt without errors. Tool: --metric wccn-tm (label-free).
  Queued GPU 6: p8_mid5M_gpu6, p7_cath_tool (CATH in final tool configuration), p7_tool_wtm; cpu2: p8_fs_curve5M, p8_fs_curve3.
- 22:29 (date) FOUND: Foldseek runs on the nested subsets (0.5 M, 5 M) report wrong AFDB target names: createsubdb subset
  the data but the header DB kept all 7.5 M entries (m_500000_h.index 7,514,979 lines vs m_500000.index 511,211), so after
  concatdbs data key 11211+i shows the header of the i-th FULL-DB entry. The searches ran on the right entries and SCOPe
  targets (first in the DB) are named correctly, so all SCOPe-label recall numbers for Foldseek stand. Affected: structure
  truth / structure precision for Foldseek (0.063 was mostly wrong names) and p1g2's alignment of Foldseek lists (93 % of
  pairs skipped, since the names were not in the 0.5 M DB). Fix: phase8/fs_fix_names.py (maps names back), truth_eval reads
  /dev/shm/zerop_master/fs_fixed; job p1g5_align_fsfix (x3) aligns the corrected lists and checks 0p TM vs Foldseek TM.
  7.5 M runs use the full DB (no subset) and are unaffected. Queued x3: p1w_2lvl_middle (64 B codes -> WCCN rerank -> middle).
- 22:32 (date) p1g5 validated the Foldseek name fix (Foldseek TM vs 0p TM correlation 0.69/0.85 after, 0.03/0.01 before).
  truth_eval rerun: on structure truth Foldseek is strong: exhaustive recall@1000 0.323, prec@100 0.744; max-seqs 10k 0.246/0.716
  (81 ms CPU16); default 0.165/0.683; ours middle 10k 0.168/0.686, middle 50k 0.215/0.744, plain 0.102/0.578; 0p 0.076/0.478.
  STORY and phase 1 RESULTS corrected (the "highest precision" claim is withdrawn). p1g4 (50k dense truth) still pending.
- 22:36 (date) CATH in final tool config (p7_cath_tool): WCCN K1000 H 0.721 T 0.154 at 4.45 ms (+0.069 H vs 0p default);
  K2000 6.93 ms: vs 0p exhaustive H +0.001 [-0.005, 0.010], T +0.006 [0.001, 0.012]. Phase 7 RESULTS.
  Coordinator 22:40 (structure truth gap): truth_eval extended (recall/precision at 100/300/1000 with fixed denominators,
  dense-only truth, list length); make_union_dump.py + middle2 PAD support; queued x2 p1u_union05 (Foldseek-ms10k alone /
  vec5k+fs5k / vec9k+fs-default / vec5k+ungapped1k, all with our middle stage), GPU 6 p8_fsgpu (Foldseek-GPU at 0.5 M / 5 M,
  subset DBs built with headers subset and checked). Foldseek subset DB bug cause: createsubdb on the main DB writes _h etc.
  as symlinks to the full DB, and the scripts then skipped the explicit _h subset because the file existed.
- 22:44 wccn-tm tool (label-free): default 4.10 ms, SCOPe all 0.922/0.687/0.247 (all targets met, no label used);
  CATH K1000 H 0.716 (WCCN 0.721). Truth audit with 50k-deep dense truth: pipelines add 27 of 5,265 truth targets/query;
  dense-only P@1000: ours middle50k 0.266, Foldseek exh 0.360, ms10k 0.292 -> gap is real, not a pool artifact.
  p8_fsgpu failed (my cleanup deleted the DB the padded DB links to); fixed, requeued. 5 M dense structure truth queued
  as 9 independent 0.5 M chunks (phase1/truth5M_chunk.py, jobs p1t5_chunk1-9 on x0-x3; expansion on disk, deleted).
- 22:49 union 0.5 M: vec5k+fs-ms10k5k + middle P@100 0.765 (Foldseek exh 0.739), P@1000 0.292 (exh 0.360); Foldseek-GPU 0.5 M default 23 ms/q, ms10k 82 ms/q (wall incl. DB load).
- 23:39 GPU 6 lane paused (STOP, another user on GPUs 4-7). GPU work moved to x0-x3.
  zerop-lane failures explained: p8_fsgpu #1 deleted the DB its padded DB links to (fixed); p8_fsgpu #2 actually
  finished (all outputs written) but its last line '[ $n = 500000 ] && ...' returned 1 for n = 5 M; p1u_union5M #1 ran
  before Foldseek-GPU lists existed (by design); p8_fsgpuz_union5M died in the candidate expansion at 23:11 (GPU 6
  memory taken by the other user, most likely); requeued on x0. p1w_2lvl_middle failed: scale_recall had no dump for
  two-level runs; added, requeued on x3. Earlier p3_s1_scan_timing failures were fixed then (p3_scan54M ok).
  Results: Foldseek 5 M curve + Foldseek-GPU 0.5/5 M (phase 8 RESULTS); wtm on structure truth ~ DEV-WCCN (keep WCCN
  default); 5 M union fsg10k-only 0.258, vec5k+fsg5k 0.437 (SCOPe sf, swn/rrfn).
  5 M truth chunks done: 3,5,6,7,9; running 1,4,8; pending 2. Killed my waiting p8_cpu16_quiet (it blocked zerop_cpu
  all night); requeued behind p1t5_eval (waits for the 9 chunks, then truth5M_eval + truth_eval).
  New: p1u_big (x2: k-mer prefilter 20k + vector unions, budgets 10k/20k, 0.5 M and 5 M), p8_xlane_timing (x1; borrowed
  A40, GPU UUID recorded), p8_fs_5Mlists2 (cpu2).
- 00:39 Collected: 9/9 5 M truth chunks; p1t5_eval; union reruns; Foldseek-GPU borrowed-lane repeats (GPU 1:
  0.5 M default 27-30 ms/q, ms10k 94-96 ms/q; 5 M 79-84 / 200-209 ms/q, load 110-134); tool default on borrowed GPU 1
  4.16-4.23 ms (GPU 6: 4.08). Two-truths curve built (phase8/curve, RESULTS): ours wins <= 60 ms, union pipelines match /
  beat Foldseek max-seqs 10k at equal time and lead P@100, Foldseek exhaustive leads P@1000 at depth (0.691 vs 0.650 at 5 M).
  New jobs: x0 p1u_05_sweep (budgets 5k-50k), x1 p8_xlane_timing2 -> p1u_gpupref (GPU prefilter as cheap first pass),
  x2 p1u_big -> p1u_5M_75M (all-source 5 M, 7.5 M union), x3 2lvl -> p1_modes_scale (fast/sensitive at 0.5/5 M),
  cpu2 p1_depth_gap (what the missed neighbours look like) -> p6_calib_final (Table 6 with frozen tool).
- 00:40 queued 7.5 M structure truth (chunks 10-14 on x0/x1/x3, guard: wait while work dir > 100 GB) + p1t75_eval (cpu2).
- 01:36 Miss analysis answered: missed neighbours are domain-in-long-protein hits (median Lt/Lq 3); for the union
  pipeline 64 % are already in its candidates and rank 1k-5k by SW/sqrt(min L) -> scoring/selection problem; window
  vectors do not help. Queued 3D on top 2k/3k/5k (x1 0.5 M, x3 5 M). 7.5 M two truths done (RESULTS phase 1).
  End-to-end timed runs at 0.5 M queued on x0 (p8_e2e05). middle2: MID_VARIANTS, MID_R3D_N options.
- 01:41 KEY: 3D on top 3000 by SW/sqrt(min L) instead of 1000 closes the 0.5 M depth gap: union WCCN10k+GPU-prefilter10k P@1000 0.302 -> 0.361 (Foldseek exhaustive 0.360), P@100 0.780 (exh 0.739), SCOPe sf 0.733; WCCN middle 10k 0.246 -> 0.284. GPU prefilter 50 ms/q at 5 M (CPU k-mer 295). Queued: e2e wide set (x0), 7.5 M GPU-prefilter union with wide 3D (x1); 5 M wide on x3.
- 01:53 engine v7 --rescore-topn built (bin_fe/zerop_fe_gpu_v7); engine e2e at 0.5 M: default 13.1, middle10k 43.8, middle10k+3D3k 49.0, GPU-prefilter union+3D3k 111 ms/q (engine, excl DB open). Wide 3D (5k) union: P@1000 0.370 > Foldseek exh 0.360 at 0.5 M.
- 02:00 5 M wide 3D: union k-mer + 3D 5k P@1000 0.717 > Foldseek exh 0.691; P@100 0.935 > 0.910.
- 02:16 RAM disk was 154 GB (> 150): compressed finished intermediates in place with zstd (p1i/{cands,hits}*.tsv from traindata, fs_scope/fs_exh_{aa,3di}.tsv from phase 0); decompress with zstd -d to reuse.
- 02:25 7.5 M: union+3D5k P@1000 0.767 > Foldseek exh 0.746. Foldseek-GPU 7.5 M 98/213 ms. make_union_dump comment bug (02:15-02:25) broke 3 jobs; fixed, requeued.
- 02:37 found: at 5 M the engine streams candidates (DB > GPU) and v7 falls back to the v1 SW kernel (no int16 bound for > 32 M residues): union engine 250 ms/q at 5 M vs 101 at 0.5 M, so 'N-independent engine time' in the curve was wrong for 5/7.5 M. v8 adds --bound-scan-max-res; jobs p8_eng_scale5M/75M measure v7 vs v8 at scale for all curve pipelines.
- 02:45 p8_e2e_engine75M FAILED: its compact-store expansion was OOM-killed (two other expansions held ~230 GB each). Requeued with one-expansion-at-a-time wait.
- 02:59 HOLD-OUT B (300 new TEST queries): union+3D5k − Foldseek exh = +0.028 [0.017, 0.040] P@1000, +0.048 P@100. Gate met.
- 03:17 7.5 M scan measured: 0.276 ms/q (B512 thresh; estimate was 0.25). p3_scan75M then failed on the irrelevant argpartition upper-bound config (bad_alloc).
- 03:35 hold-out B label-free union+3D5k − Foldseek exh = +0.026 [0.015, 0.038] @1000. Label-free at 5 M 0.714 > 0.691.
- 03:57 plan debug: at 5 M the candidate DB needs ~57 GB packed > 47 GB VRAM: streaming intrinsic. Cancelled the 5 M part of p8_plan_debug (killed while waiting).
- 04:28 label-free union+3D5k at 7.5 M: P@1000 0.764 > Foldseek exh 0.746.
- 04:50 shm 143->137 GB: zstd'd runs/fe5_all_*.tsv (finished p2 lists; decompress with zstd -d).
- 05:02 fold-cluster bootstrap at 5/7.5 M: @100 significant for all unions; @1000 significant only for k-mer union (GPU-prefilter CI includes 0). Abstract softened.
- 05:09 x1/x3 left idle on purpose: x0 runs the v10 7.5 M timing (p8_eng_scale3_75M); extra host load would perturb it, and no remaining job fits before 05:35.

## 05:33 state of the depth-gap work (coordinator 05:31: GPU 6 STOP lifted; x lanes close 05:50)
- Gap closed on accuracy: union (our vectors 10k + Foldseek prefilter 10k) -> middle stage (SW over 20k, top by SW/sqrt(min L))
  -> 3D on the top 5k beats Foldseek exhaustive on the method-independent structure truth at 0.5 / 5 / 7.5 M
  (P@1000 0.372 / 0.717 / 0.767 k-mer, 0.370 / 0.710 / 0.759 GPU prefilter, vs 0.360 / 0.691 / 0.746; P@100 0.948 vs 0.923 at 7.5 M).
- Statistics (10,000-replicate fold-cluster bootstrap): significant at @100 at every size; at @1000 significant on
  hold-out B (all unions, e.g. +0.028 [+0.013, +0.046]) and at 5 / 7.5 M for the k-mer union only; GPU-prefilter union
  @1000 at scale +0.019 / +0.013 with CI including 0 ("equal or better"). 3D on 10k: +0.003 (5 M), not worth it.
- Label-free (wtm) union: same picture (hold-out +0.026 [+0.011, +0.044]; 7.5 M 0.764).
- Time (borrowed A40s, measured at each size): 116 / 239 / 267 ms per query vs Foldseek exhaustive 0.78 / 6.6 / 9.1 s.
  Streaming of candidates from host memory costs ~37 ms at 0.5 M (forced) and more at scale; v10 threaded gather -5..-12 %,
  v11 threaded 3D gather no gain (serial chunk pipeline is the cost).
- Now on GPU 6 (lane zerop, in order): p8_e2e_gpu6 (all 0.5 M modes, 2 reps), p8_eng_scale_gpu6_5M, p8_eng_scale_gpu6_75M
  (v10, eight pipelines), p8_fsgpu75M_gpu6 (Foldseek-GPU timing). These replace the borrowed-GPU times in Tables 12/2.
  CPU: p8_zz_cpu16_quiet running (quiet-machine CPU timings).
- 05:49 GPU 6 queue: eng_scale_gpu6_5M running, then eng_scale_gpu6_75M, fsgpu75M_gpu6 (agent-free; curve picks them up automatically on rerun of phase8/curve_two_truths.py).

## 06:41 coordinator 06:0x hardening order; verifier result
- Verifier (independent Opus helper, raw files only): recomputed tables match; BUT Foldseek exhaustive at 5 M / 7.5 M / hold-out B
  used -e 10 (protocol: -e inf). On complete queries the 7.5 M gain is ~0 at @100 and negative at @1000. Scale + hold-out claims
  SUSPENDED in RESULTS / STORY / abstract. Rerun queued: jobs/p8_fs_exh_einf.sh (cpu2): B, 7.5 M, 5 M with -e inf.
- 0.5 M set A stands; on independent TM-align truth larger (+0.043 @1000). Truth for tables is leak-free; scorer bias noted
  (0p truth scores all our pairs, not 14 % of Foldseek's top 1000) -> report TM-align truth alongside.
- Dependency on Foldseek's prefilter now stated in STORY and abstract. Next: own GPU candidate source in the engine.
- GPU 6 final timings done for 0.5 M, 5 M, 7.5 M engine (phase8/e2e_gpu6, eng_scale_gpu6); Foldseek-GPU 7.5 M timing running.

## 07:15 owner instruction 07:05: finish, do not extend
- Hold-out B vs Foldseek exhaustive -e inf: @100 +0.033 [+0.021, +0.045], @1000 -0.002 [-0.012, +0.008] -> "better at the top,
  equal at depth 1000". STORY 4b, Limits and abstract rewritten with final numbers; scale accuracy marked provisional.
- Own-prefilter attempt stopped (negative: 1/3 of Foldseek's prefilter coverage); dependency stated as a limit.
- Still running (cron queues finish them): cpu2 p8_fs_exh_einf (7.5 M then 5 M with -e inf; ~1.5-2.5 h), cpu
  p8_zz_cpu16_quiet (waits for load < 24; may not start while the machine is busy). After they finish: truth5M_eval.py for
  5000000 and all (needs fs_exhinf_* added to its list globs), curve, make_paper.sh.

## 09:40 owner 08:10: Foldseek-GPU first-class (done)
- p0_fsgpu_bench (GPU 6, gpuserver-resident DB, 3 reps, idle-GPU check): SCOPe40 TEST default 0.879/0.573/0.125 at 6.6 ms;
  max-seqs-all -e inf 0.897/0.602/0.136 at 56 ms (= Foldseek CPU exhaustive). CATH default 0.627/0.092 at 7.4 ms; max-all
  0.680/0.111 at 141 ms. Ours beats both on SCOPe40 TEST and CATH (all paired CIs exclude 0); at 1 % FDR Foldseek-GPU slightly
  ahead on SCOPe (0.216 vs 0.206). Table 2a + Fig. 3 points + STORY/abstract (Foldseek-GPU named main competitor; GPU/CPU split
  stated). Scale curve: x_FoldseekGPU time columns.

## 2026-12-18 12:30 UTC: speed v2 and the lossy 7.5 M store measured; paper updated
- sp_10 (GPU 7, quiet): zerop_compact v2 byte-identical to v1; expand of the real batch union K 3,000 / batch 300 331 ms/query
  (v1 486), K 10,000 / batch 300 856 (v1 1,496), single query K 3,000 917 (v1 1,082). GPU z3 30k entries 217 ms vs 4,491 CPU,
  99.999 % int8 identical. Warm int8 z3 rerank from host RAM: 8.4 ms per 30k shortlist. Stage sum at 7.5 M: 367 ms/query;
  1 B est 410 (Foldseek-GPU 1,195 est, v2 27,606 est).
- lz_10 (GPU 6): whole 7.5 M store encoded at δ 0.45 Å: 1.259 B/res coordinates (2.47 GB, 293 s on 50 threads), total 1.68 B/res
  with codes and 3Di. K 3,000 on lossy coordinates vs lossless: P@100 0.869 vs 0.874 (0p-TM), identical under TM-align
  (0.939 / 0.694); vs Foldseek-GPU @1000 −0.065 [−0.095, −0.036] (0p-TM).
- paper_table.py: fixed row keys (middle2 labels the 3D-on-1k variant "K3000_swn"; engine K3000 = swall + swn r3d timings),
  added the "lossy store + speed v2" row and footnotes, incl. the caveat that 7.5 M precision of the speed rows is that of the exact
  rerank (PCA rerank scored on SCOPe only).
- Paper: Tables 13 (v2 head to head + simplification), 14 (1 B databank), 15 (speed + lossy store) in paper.ipynb; STORY update
  section; html rebuilt with make_paper.sh and copied to frontier_testbed/papers/show.

## 2026-12-28 18:50 UTC: relaunch of the planned work (STATUS.md), queues open until 2026-12-30 18:47 UTC
- License check from git metadata: LICENSE changed only in 1fb68f4 (2026-12-25). `~/zerop_v2` = b369db8 (2026-12-17, MIT) may be used; no fetch or pull.
- Downloads: about 384-388 of 500 GB used by both projects (ledger `frontier_testbed/DOWNLOADS.md`). One shared partial AFDB50 pass by the FoldFusion lead: all sequences and 3Di, about 80 % of the C-alpha records.
  Every full-AFDB50 result here therefore covers the first ~80 % of the archive (not a random sample).
- E30/E30b: finished intermediates on the RAM disk compressed in place (226 -> 131 GB, `.zst` tested before removal, restore with `zstd -d --rm`; lists in `e_review/nm/e30/files*.txt`).
- E31 (lane zerop): zerop v2 with 10,000 candidates on SCOPe40 and CATH S40, `phase1/e31_eval.py`.
- E32: decode of the coarse trace on the GPU inside the second stage, `phase3/rs_gpu` (`zresc.cpp` with -DZRESC_CUDA + `zdec.cu`), byte comparison with the CPU version. E39: times on a quieter machine (load < 80).
- E34: 3Di scan with 5 bits per residue in GPU memory, `phase3/scan5/libmarv_5bit.patch` (libmarv in FoldMason's MMseqs2, 65a8c085), against the unmodified build: same lists?, memory, time.
- E33 (zerop_cpu): AFDB50 -> compact stores `scratch/af50/store*` with `phase3/big/zstream` (stream encoder, byte-identical to `zcodec_v2 encode` on 25,000 entries). E35 (GPU): search end to end. E36 (zerop_cpu2):
  scoring with exact TM-align, original C-alpha records of the hits from the shared chunks, then `CA_DONE_zerop`.
- E38: domain-level vectors (`phase3/dom/domcut`, `phase1/e38_domvec.py`): whole chain, structural domains, equal-length pieces (control), 7.5 M, recall of the 100 closest entries.
  Cut threshold fitted on the SCOPe development folds (10 % of single domains are cut; test folds 9 %).
- E31 result (accuracy; repeats 2-3 are for the times): ROC5, exclusive, family / superfamily / fold, 95 % intervals over folds in `e_review/nm/e31/eval_*.json`. SCOPe40 test folds: v2 with 10,000 candidates 0.921 / 0.686 / 0.215
  (1,000 candidates 0.910 / 0.662 / 0.200); this work, family ranking 0.911 / 0.640 / 0.186. CATH q1000: 0.990 / 0.733 / 0.151 (1,000: 0.990 / 0.707 / 0.135); this work, family ranking 0.998 / 0.718 / 0.129.
  v2 with 10,000 is better than this work at superfamily (SCOPe +0.047 [+0.033, +0.061], CATH +0.015 [+0.006, +0.023]) and fold level on both sets. The paper must say so.
- 19:14-19:20 UTC INCIDENT (own fault): the rehearsal of E36 emptied the shared `data/afdb50_sample/fsdb/afdb50.lookup`: `foldseek createsubdb` links `.lookup`, `_mapping`, `_taxonomy` of the new database to the source, and the script
  wrote to that name. Rebuilt from `fs_scale/m_all.lookup` (third column minus 11,209) and the keys of `afdb50_mapping`: original size to the byte (831,714,178), all 7,503,768 names equal to the headers.
  No old checksum existed. Rule: after `createsubdb` remove the links before writing.
- E32 result: `zresc_gpu` writes the same bytes as the CPU version (300 queries, 3 M pairs, both modes) and as the list of 24 December. First version was slower with realignment (batches of ~18 queries with a barrier: 57 s against 44 s);
  with a pool of single queries over four buffers 20.2 s against 41.3 s for the second stage (one run each, load 117-127, E38 on the same GPU). Decoding: 4.8 s on the GPU instead of ~380 CPU seconds. Clean times: E39.
- E34: first build had no CUDA (FOLDMASON_CUDA is another option; ENABLE_CUDA=1 is needed) and FoldMason's scan has no `--mask-n-repeat`; both fixed. By hand: the lists of the 5-bit build are byte-identical to the
  unmodified build (300 queries, 7.5 M, lists of 10,000, md5 8f1a05e2). Memory and times: queued.
- E36 rehearsed on 94,134 entries (all steps; scoring stopped after the pair list was complete, to stay within 50 threads).
- E34 by hand: peak GPU memory of the scan at 7.5 M 1,604 MiB (5 bits) against 2,312 MiB (unmodified); the difference is 0.375 bytes per residue, as expected. The patch is in the binary (checked), lists identical.
- E35 rehearsed on 94,134 entries (GPU server, both second stages, lists); its 5-bit part was tested by hand only.
- 20:10 UTC: the shared AFDB50 pass ends at 88 GB instead of 102 GB: C-alpha for about 66 % of the 66,725,340 entries (~44 M), not 80 % as written above; sequences, 3Di and headers are complete. Jobs now read only complete, consecutive chunks
  (`jobs/af50_chunks.sh`), never `.part` files. No further large download.
- E38 result (e), 7.5 M, set A, share of the 100 closest entries (exact TM-align, query-normalised) in the first 1,000 / 10,000 / 50,000 candidates: whole-chain vector 0.274 / 0.387 / 0.476; whole chain + structural domains 0.506 / 0.660 / 0.742;
  whole chain + equal-length pieces 0.382 / 0.541 / 0.642; string scan 0.672 / 0.821 (0.850 at 20,000). At 10,000: domains minus whole chain +0.273 [+0.234, +0.318], minus equal pieces +0.119 [+0.095, +0.145], minus string scan
  -0.161 [-0.200, -0.120]. So most of what one vector per chain loses is lost by averaging over domains, but vectors still find fewer neighbours than the string scan. Cost: 7.0 M extra vectors for 7.5 M chains (1.9 per entry
  in total). Caveats: the queries are single domains; the truth pool comes from string and vector searches (0p, Foldseek), not from domain vectors, which can only lower their recall; SCOPe hits do not count as truth.
- E30b had compressed `p8s_500000/dense_truth50k.tsv`, which the truth scripts read: restored. If `phase1/e_summary.py` is run again, first restore `fs_scope/fsgpu_maxall_einf_scope.tsv`, `v2/v2_scope_cpu_r1.tsv`, `lz/u3000/*`.
- E34 result (c), 7.5 M, 300 queries, GPU server: lists of 10,000 identical for all 300 queries; GPU memory 1,581 against 2,289 MiB; median 74.8 (72.7-82.3) against 72.6 (71.7-74.2) ms per query, 9 runs each, alternating, no foreign GPU process,
  load 102-219. The patch only supports a database that fits into GPU memory as a whole. Not integrated into Foldseek's search command (built on FoldMason's copy of the library).
- E33 done: 43,465,746 AFDB50 entries (65.1 % of 66,725,340; first 88 GB of the archive), 11.74 G residues, stores 18.4 GB, 1.569 B/residue with the SCOPe store, trace rmsd 0.225 A; unpacking at the start of a session 87 s (40 threads).
- E35 running at 21:36 UTC, 43,476,957 entries: Foldseek scan + string alignment 490 (479-515) ms per query (3 runs, load 89-104), whole search with GPU decode 572 ms (first run, load 160).
