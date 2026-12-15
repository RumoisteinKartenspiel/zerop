# Master plan: the smallest, fastest and most accurate 0p-style structure search

Written 2026-12-15. Supersedes the "Next questions" list in `docs/FRONTIER_PLAN.md`, which stays as the record of
what was found. This is a plan, not a description of shipped code. Progress is logged in
`$TESTBED/zerop_master/PROGRESS.md` and, per phase, in `research/master/<phase>/RESULTS.md`.

## The claim to defend

One GPU search tool that beats upstream zerop (Boger & Doudna 2026, current `ronboger/zerop` main) and Foldseek on
all three axes **at the same time, on the same hardware, on benchmarks we did not tune on**:

| Axis | Upstream zerop today | Target | Stretch |
|---|---|---|---|
| Accuracy, SCOPe40 ROC5 fam / sf / fold, all queries | 0.887 / 0.622 / 0.204 | ≥ 0.920 / 0.680 / 0.245 | ≥ no-prefilter zerop (0.932 / 0.703 / 0.244 on the subset) |
| Speed, A40, shortlist 1000, 3D rescoring | 9.8 ms/query | ≤ 4 ms/query at target accuracy | ≤ 2.5 ms/query in a fast mode that still beats upstream accuracy |
| Size, bytes per residue at L=268 | 78 (stock), 7.9 (compact), about 11 (upstream's planned format) | ≤ 1.8 with amino acids | ≤ 1.2 without |

Why upstream cannot simply follow: its identity is "zero-parameter" (no corpus-fitted statistics, no codebooks, no
learned weights). Every gain here comes from fitted or learned parts: hubness correction, rotated sign bits, 3Di-derived
vectors, context-model codecs, a 1024-state alphabet. A tool is "ours" only where it uses them.

## Where we start (measured, SCOPe40 only)

- GPU baseline on an A40: time is linear in shortlist size; 3D rescoring is 67 % of the time, 26 % of the total is a
  second Smith-Waterman for the traceback; no gate and no `--cands-tsv` in the stock GPU engine
  (`research/frontier/exp/gpu_a40/RESULTS.md`).
- Shortlist is the accuracy bottleneck. Summed 768-byte vector (zerop 512-D + 0.5 × 3Di vector) as Stage 1:
  0.910 / 0.664 / 0.234 at stock GPU cost. Sign bits + CSLS + two-step histograms: 0.928 / 0.685 / 0.240 on the
  subset at 66 B/entry. Fusion with Foldseek TM: 0.924 / 0.689 / 0.259 (FoldFusion `research/exp_gpu`).
- CPU gate skips 75 % of rescoring without loss. Lossy coordinates lose nothing down to about 6.2 bits/res.
  The C++ codec is unfinished. Featuriser runs at 1.7 M residues/s on GPU.
- Everything was emulated around the stock engine. Nothing has been tested beyond 11,211 structures.

## Ground rules

1. **GPU 6 only** (`CUDA_VISIBLE_DEVICES=6`). Timings are taken with nothing else on the card and are repeated 3 times.
2. **No label leakage.** Anything fitted or tuned with SCOP labels: fit on superfamily half A, report on half B
   (`research/frontier/exp/accuracy/split_sf.tsv`). Final numbers come from benchmarks never used for tuning (phase 8).
3. **Measured or estimated, always marked.** Every number in a RESULTS.md names the command and the run record.
   Negative results are written down, with the reason.
4. **A phase is done only when its gate is met or its failure is documented** and the plan is adjusted in PROGRESS.md.
5. Sizes are reported per residue and per entry separately, from real files, not ideal code lengths.
6. Never use ProteinGym data.

## Phases

### Phase 0: benchmarks and baselines (everything later is judged here)
- Pull current `ronboger/zerop` main; rebuild; re-measure CPU and GPU baselines. Record the commit. Repeat before phase 8.
- Build a CUDA Foldseek (official GPU build or from source) and measure it on SCOPe40 on the same card.
- **Second benchmark, never tuned on:** CATH S40 (upstream ships calibration panels for it) with the same ROC5 and
  sens@FDR protocol at C / A / T / H levels. Optionally SCOPe 2.08 domains that are not in 2.01.
- **Scale set:** AFDB structures as distractors: Swiss-Prot (about 0.5 M) and an AFDB50 sample of 2 to 5 M
  (more if disk allows). Protocol: SCOPe40 queries; targets = SCOPe40 + distractors; report same-superfamily recall
  in the shortlist against budget, and ROC5 with distractor hits counted as ignored (unlabelled) and, as a strict
  variant, as false positives above a TM threshold checked on a sample.
- Gate: baselines reproduce published numbers within 0.003 ROC5; all three benchmark sets scripted.

### Phase 1: does the shortlist survive scale? (kill gate for the design)
- Candidates: stock cosine; summed vector; sign bits (ITQ 256/511) + CSLS; two-step with code histograms;
  **new:** several vectors per protein (per segment or per sliding window of about 100 residues, max-sim scoring),
  aimed at multi-domain targets; a vector built from the 1024-state alphabet instead of 3Di, so no backbone atoms
  beyond Cα are needed.
- Measure recall of true homologs and of the full-precision top hits at budgets 100 to 10,000 with 0.5 M, 2 M, 5 M
  distractors; extrapolate to 54 M; check that `r_t` (CSLS) from a 2 % sample still works.
- Gate: pick one Stage-1 design whose recall at 5 M distractors is at least stock zerop's recall on plain SCOPe40
  at budget 1000, at ≤ 128 B/entry. If none passes, the fallback is a two-level index (coarse sign bits over all
  entries, then full vectors for the top 0.1 %), and the size target for the index is relaxed and stated.

### Phase 2: GPU engine speed
- Port the rescoring gate (`sqrt_minl`, threshold as a search flag) to the CUDA engine.
- Keep the stage-2 result needed for stage 3 (end cell and band, or traceback for gated pairs only) so
  Smith-Waterman runs once per pair.
- Make `--tm-fast1`-style rescoring the default if metrics are unchanged on both benchmarks; add `Lq^0.25` length
  normalisation; batch and sort by length to raise GCUPS; `--cands-tsv` in the main engine.
- Gate: ≤ 4 ms/query on SCOPe40 all queries at ROC5 within 0.002 of stock, scores identical where the gate keeps a pair.

### Phase 3: native Stage 1
- Implement the phase-1 winner inside the engine: XOR/popcount or int8 scan on GPU, CSLS term (2 B/entry),
  optional second step. No Python in the search path. Index build tool with fixed, shipped rotation and tables
  (trained once on a reference set, checked on a disjoint set).
- Gate: engine reproduces the emulated accuracy within 0.002; Stage 1 for 54 M entries estimated from a measured
  5 M scan at ≤ 50 ms/query on one A40.

### Phase 4: buy back the prefilter loss with a cascade
- Pool of 5,000 to 50,000 from Stage 1 → cheap pass (ungapped or banded alignment on the 1024-state alphabet with
  a substitution table, int8, the way GPU ungapped prefilters work) → full alignment of the best 300 to 2000 →
  gated 3D rescoring. Also test: score = alignment over three tables (1024-state alphabet + 3Di + amino acids).
- Gate: at the cost of today's stock search, reach ≥ 0.920 / 0.680 / 0.245 on all queries, held out by superfamily half.

### Phase 5: the database
- Finish the C++ lossy coordinate codec (closed loop, context model, rANS): real file sizes, **bit-exact decode on
  CPU and GPU**, encoder ≥ 1 M residues/s per thread, rates measured on AFDB models as well as SCOPe40.
- Search straight from the store: decode and featurise only shortlisted entries on the GPU (≥ 1.5 M residues/s).
- Decide with data: amino acids kept (about 0.5 B/res) or spent on finer coordinates; 3Di stored (0.27 B/res),
  derived, or replaced by the Cα-only alphabet.
- Gate: ≤ 1.8 B/res at L=268 including index and names, accuracy within 0.003 of the uncompressed pipeline,
  search time within 15 %.

### Phase 6: calibration
- The new ranking invalidates upstream's Venn-Abers tables. Fit E-values or calibrated probabilities on half A,
  check on half B and on CATH; report sens@FDR with them.
- Gate: reported FDR within a factor 1.5 of observed at 1 / 5 / 10 % on held-out data.

### Phase 7: one tool
- One CLI: `build` (structures or a Foldseek DB → compact database + index), `search` with `--fast` (shortlist
  about 300) and `--sensitive` modes, TSV output compatible with the benchmark scripts. CPU fallback.
- Tests: round trip, CPU/GPU parity, a small end-to-end search in CI time. README with exact reproduction commands.

### Phase 8: the head-to-head (the only numbers that go in a paper or README)
- Same card, same day, quiet machine: this tool against upstream zerop at its newest commit (CPU and GPU), Foldseek
  CPU and GPU, on SCOPe40, CATH S40 and the AFDB-scale set. Table: size, build time, ms/query, ROC5, sens@FDR,
  peak VRAM. Pareto plot of accuracy against time with size as the third column.
- Gate: wins all three axes on every benchmark, or the write-up says exactly where it does not.

## Order and dependencies

0 → 1 first (it can change everything). 2 can run in parallel with 1 (independent code). 3 needs 1. 4 needs 2 and 3.
5 is independent until its last step. 6 needs 4. 7 needs all. 8 last.

## Risks

- Sign-bit or summed-vector recall collapses at 54 M entries → multi-vector or two-level index (phase 1 fallback).
- Closed-loop codec drift between CPU and GPU → integer-only decoder arithmetic.
- SCOPe40 over-tuning → all final claims from CATH and the scale set.
- Upstream ships its 6 B/res format and GPU improvements meanwhile → re-baseline in phase 8, never compare to old numbers.
