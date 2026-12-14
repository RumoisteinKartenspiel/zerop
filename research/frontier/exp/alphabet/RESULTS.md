# alphabet: learned discrete "0p alphabet" for the 55-D descriptors

Question: how many bits per residue can the 55-D unit descriptors be cut to, as codes, while keeping
retrieval accuracy. Everything is on the 2,000-query subset against all 11,211 SCOPe40 targets, with the
stock engine and benchmark flags (harness.FLAGS) and stock Stage-1 vectors unless stated otherwise.
The work was time-boxed and stopped early by the coordinator. What was skipped is listed at the end.

Reference points (subset, ROC5 fam / sf / fold):
- stock 0p, no rescoring: 0.881 / 0.596 / 0.180. With `--rescore3d`: 0.899 / 0.640 / 0.215. I re-ran
  both search modes with 4 threads and got the same numbers.
- Foldseek (earlier run, all queries): 0.860 / 0.580 / 0.146. Noise is about ±0.005 (CI half-width about 0.01).

## Method (measured)
- Codebooks are fitted on 400k random valid residues (`fit_codebooks.py`, seed 7).
  - `vq_K`: spherical k-means (own numpy code, 20 to 30 iterations), unit centroids. For K ≤ 64, one of
    the K symbols is the invalid-residue code; there are 28,977 all-zero rows, 1.5 %.
  - `pq_mx256`: PCA rotation, dimensions spread over m groups balanced by variance, then L2 k-means
    with 256 centroids per group.
  - `rvq_mx256`: stage 1 is spherical k-means with 256 centroids; the later stages are L2 k-means with
    256 centroids on the residuals.
  - Invalid rows always get their own code and reconstruct to a zero vector.
- How a coded DB is built:
  - The reconstruction is renormalized to unit length (engine-native).
  - It is written straight into the 0PDBv4 files (`.feat_u8` and `.rscale_f32`). The other stock
    files are symlinked.
  - This uses the same int8 quantizer as `createdb` (Q_INT8_MAX = 90). I checked it: rebuilding the
    stock files from the float set gives the same bytes except 55 rounding ties. So this equals
    `make_db(feat=recon)`, about 8x faster.
- The two modes (`alpha.evaluate`):
  - **asym**: `qdb=Q_SUB_DB`, i.e. full-precision queries against coded targets.
  - **sym**: queries are looked up by name in the coded DB.
  - Each is run with r0 (no `--rescore3d`) and r1 (`--rescore3d`).
- Rates (`rate.py`) are held-out code lengths from a static context model.
  - Interpolated Dirichlet back-off over the context chain (order 0 → previous code → previous 2 codes).
  - Counts come from half the superfamilies and the code length is measured on the other half.
    The halves are then swapped and the results averaged (split by superfamily, seed 12345).
  - The back-off strength is the best of 4 values.
  - For PQ/RVQ, the sub-codes of a residue are coded one after another, each with the earlier
    sub-codes of the same residue as context. So "H0" is the joint order-0 cost.
  - At K ≥ 1024, order-2 contexts are too sparse for 1.95M residues. "Best context H" is the best
    level, which is a valid held-out estimate, not the true limit.

## Rate-accuracy curve (fit on all domains; ROC5 fam / sf / fold)

Bits per residue for the code string alone, without the amino acids:

| codebook | log2K | H0 | best context H | asym r0 | asym r1 | sym r0 | sym r1 |
|---|---|---|---|---|---|---|---|
| vq_20 | 4.3 | 4.21 | 3.40 | 0.817 / 0.473 / 0.116 | 0.872 / 0.583 / 0.180 | 0.743 / 0.378 / 0.073 | 0.850 / 0.543 / 0.154 |
| vq_64 | 6.0 | 5.91 | 4.82 | 0.845 / 0.522 / 0.142 | 0.885 / 0.603 / 0.197 | 0.801 / 0.452 / 0.106 | 0.870 / 0.578 / 0.172 |
| vq_256 | 8.0 | 7.87 | 6.65 | 0.858 / 0.549 / 0.158 | 0.890 / 0.618 / 0.206 | 0.833 / 0.507 / 0.133 | 0.881 / 0.601 / 0.194 |
| vq_1024 | 10.0 | 9.82 | 8.92 | 0.864 / 0.562 / 0.167 | 0.893 / 0.625 / 0.211 | 0.853 / 0.540 / 0.152 | not run |
| vq_4096 | 12.0 | 11.78 | 11.77 | 0.871 / 0.573 / 0.172 | 0.895 / 0.630 / 0.214 | 0.860 / 0.558 / 0.161 | not run |
| pq_2x256 | 16.0 | 12.52 | 11.51 | 0.867 / 0.564 / 0.166 | not run (killed) | 0.853 / 0.540 / 0.152 | not run |
| rvq_2x256 | 16.0 | 14.01 | 12.95 | 0.870 / 0.573 / 0.171 | 0.895 / 0.630 / 0.209 | 0.860 / 0.557 / 0.159 | not run |
| pq_4x256 | 32.0 | 24.23 | 23.68 | 0.873 / 0.578 / 0.174 | not run | 0.866 / 0.563 / 0.166 | not run |
| rvq_4x256 | 32.0 | 27.20 | 26.14 | 0.877 / 0.587 / 0.176 | not run | 0.873 / 0.579 / 0.170 | not run |

The searches took 33 to 145 s for r0 and 155 to 260 s for r1, with 4 threads, niced, on a machine with
load average 90 to 140. These are not speed numbers.

Crossings:
- **Without rescoring, no alphabet reaches stock 0p r0** (0.881 / 0.596 / 0.180).
  - The best is rvq_4x256 asym at 26 bits/res: 0.877 / 0.587 / 0.176. That is still −0.004 / −0.009 / −0.004.
  - Superfamily ROC5 is the most sensitive level, and the curve gains only about 0.01 per doubling of K.
- **Against Foldseek** (0.860 / 0.580 / 0.146):
  - Fold ROC5 already beats Foldseek at vq_256 (0.158). Family ROC5 matches at vq_256 to vq_1024
    (6.7 to 8.9 bits).
  - Superfamily ROC5 never reaches 0.580 without rescoring; the best is 0.587 at 26 bits. At 12 to 16
    bits it is 0.573.
- **With rescoring**, using the stored C-alpha:
  - vq_64 asym r1 (4.8 bits) is 0.885 / 0.603 / 0.197. That beats stock 0p r0 and Foldseek on every level.
  - vq_256 asym r1 (6.7 bits) is 0.890 / 0.618 / 0.206.
  - vq_4096 and rvq_2x256 asym r1 are 0.895 / 0.630 / 0.214 and 0.895 / 0.630 / 0.209. That is within
    about 0.004 / 0.010 of stock r1 (0.899 / 0.640 / 0.215), so at the edge of noise on fam/fold and
    slightly below on superfamily.
  - **The smallest alphabet within noise of stock r1 is vq_4096: about 11.8 bits/res, asym r1.**
- Asymmetric mode is always better than symmetric. The gap is largest at small K (vq_20 r0 fam
  0.817 vs 0.743) and shrinks to about 0.005 at 32 bits.
- PQ is worse than RVQ at equal log2K. But its codes are more compressible: pq_2x256 needs 11.5 real
  bits/res and is about equal to vq_4096 at 11.8.

## Rate with the amino-acid sequence (bits/residue, held-out)

| codebook | code best | aa best | code+aa separate | code given aa (best) | aa given code (best) | joint best |
|---|---|---|---|---|---|---|
| vq_20 | 3.40 | 4.16 | 7.56 | 3.39 | 4.10 | 7.50 |
| vq_64 | 4.82 | 4.16 | 8.98 | 4.94 | 4.08 | 8.90 |
| vq_256 | 6.65 | 4.16 | 10.81 | 7.00 | 4.04 | 10.70 |
| vq_1024 | 8.92 | 4.16 | 13.07 | 9.31 | 4.01 | 12.93 |
| vq_4096 | 11.77 | 4.16 | 15.92 | 11.58 | 4.01 | 15.73 |
| pq_2x256 | 11.51 | 4.16 | 15.67 | 12.19 | 4.06 | 15.57 |
| rvq_2x256 | 12.95 | 4.16 | 17.11 | 13.45 | 4.05 | 17.00 |
| pq_4x256 | 23.68 | 4.16 | 27.84 | 24.56 | 4.14 | 27.82 |
| rvq_4x256 | 26.14 | 4.16 | 30.30 | 26.71 | 4.07 | 30.21 |

- The amino acids cost 4.17 bits at order 0 and 4.16 bits with 2 previous residues as context.
- Conditioning the amino acid on the code saves only 0.06 to 0.16 bits/res. Conditioning the code on
  the amino acid saves nothing measurable: the longer context chain made it worse with this estimator.
  Code and sequence are close to independent, so the joint cost is about the sum.
- Context (previous codes) saves about 0.8 to 1.2 bits for K ≤ 256: vq_20 4.21 → 3.40, vq_256 7.87 → 6.65.
  It saves almost nothing at K = 4096 with this much data.
- Totals, alphabet plus sequence (not counting coordinates or per-entry Stage-1):
  - vq_64: 8.9 bits/res (1.1 B)
  - vq_256: 10.7 bits/res (1.34 B)
  - vq_4096: 15.7 bits/res (1.97 B)
  - Stock stores 55 B (features) + 4 B (rscale) + 1 B (amino acid) per residue.

Per-entry costs:
- These codes add nothing per entry; Stage-1 stays the stock fp16 512-D vector (1,024 B/entry).
- A model (codebook plus context table) is stored once:
  - vq_256: 56 KB in fp32.
  - vq_4096: 0.9 MB.
  - An order-2 context table at K = 256 has at most 16.7M cells. That is irrelevant at 54M entries but
    matters at SCOPe size.

## Middle filter: the vq_256 asym code score as a re-ranker (measured, `middle_filter.py`)

Setup: of the 1,000 Stage-1 candidates per query, keep the best N by a given score. Then measure what
fraction of the stock final top-100 (stock `--rescore3d` hits, `baseline/sub_r3d1.tsv`) is kept.
Averaged over the 2,000 queries:

| keep N of 1000 | vq_256 code SW score | stock full-precision SW (r0) | Stage-1 cosine |
|---|---|---|---|
| 100 | 0.658 | 0.773 | 0.348 |
| 200 | 0.845 | 0.946 | 0.497 |
| **300** | **0.919** | 0.983 | 0.601 |
| 500 | 0.975 | 0.998 | 0.752 |

- Keeping 300 by the 8-bit code score keeps 92 % of the stock top-100. Full-precision SW keeps 98 %
  and Stage-1 cosine 60 %.
- The final top-100 includes non-homologous tail hits, so recall of true homologs is probably higher.
  That was not measured.
- Not measured either: the end-to-end ROC5 of "code SW → top 300 → full SW + rescore".

## Speed (measured, but noisy)

I built a copy of the engine, `cpp/sw_lut` (`cpp/sw_fast_0p_mmap.cpp`, patch marked `exp/alphabet`):
- Env `ZEROP_LUT_CB` / `ZEROP_LUT_CODES` switch it to an asymmetric code-LUT mode.
- Per query it precomputes a float profile `cos_scale*sw_scale*rscale_i*dot(q_i, centroid_c)` for all
  K codes, in the striped layout.
- The Stage-2 unary build then becomes one profile load plus the amino-acid offset per target residue,
  with no 55-D int8 dot products.
- It supports additive multi-stage tables (RVQ/PQ) and is built with system g++ 11 and the stock flags.

Results:
- **Accuracy is identical to the stock engine on the coded DB.** vq_256 asym r0 gives
  0.858 / 0.549 / 0.158 and the same sens@FDR.
- Timing was two back-to-back pairs, 4 threads, on a heavily loaded host (load 90 to 140), Stage-2 seconds:
  - pair 1: stock 114.2 vs LUT 71.1
  - pair 2: stock 56.0 vs LUT 52.7
- So the LUT path is **at best modestly faster (≤ about 1.1x in the cleaner pair)**. The Farrar DP
  (forward plus reverse pass) dominates Stage-2, not the descriptor dot products.
- A large speedup would need the DP itself to change: 8-bit lanes, which a small-integer profile
  allows, or skipping the reverse pass. I did not test either.

## Generalization (fit on all domains, scores split by query half)

Halves are superfamily halves (seed 12345). Of the subset queries with family positives, 825 are in B (n_queries in the JSON).
For comparison, stock r0/r1 split by half was not computed.

| run | A-half queries | B-half queries |
|---|---|---|
| vq_256 asym r0 | 0.862 / 0.527 / 0.166 | 0.854 / 0.568 / 0.150 |
| vq_1024 asym r0 | 0.867 / 0.540 / 0.175 | 0.861 / 0.582 / 0.159 |
| vq_4096 asym r0 | 0.872 / 0.551 / 0.179 | 0.869 / 0.593 / 0.164 |
| rvq_2x256 asym r0 | 0.872 / 0.553 / 0.181 | 0.868 / 0.591 / 0.160 |
| vq_256 asym r1 | 0.897 / 0.607 / 0.223 | 0.883 / 0.628 / 0.187 |
| vq_4096 asym r1 | 0.902 / 0.618 / 0.230 | 0.889 / 0.641 / 0.195 |

The proper test was **not run**: codebooks fitted on half A only, evaluated on B queries. The code
supports it (`fit_codebooks.py halfA ...`, `run_curve.py halfA ...`). The rate numbers are already
held-out across superfamily halves; that is the context model, not the codebook. The codebooks are
unsupervised and fitted on 400k of 1.95M residues, so I expect little overfitting, but this is not
verified.

## Skipped (because of the time-box and the coordinator's change of plan)
- The halfA codebook-generalization runs.
- sym r1 for K ≥ 1024. asym r1 for pq_2x256 (killed mid-run), pq_4x256 and rvq_4x256.
- Stage-1 recomputed from reconstructed descriptors. The script `stage1_recompute.py` is written but
  was never run.
- The inventive variants:
  - aa-conditioned codebooks (`vqaa_K`, implemented in `fit_codebooks.py`, not run)
  - cell-mean (shrinkage, score-aware) reconstruction (implemented as recon `mean`, not run)
  - a learned K×K substitution table
  - retuning cos_scale/shift for coded targets
- A clean speed measurement on an idle host.

## Files
- `codebooks/vq_{20,64,256,1024,4096}_centroids.npy`: unit centroids (K×55, float32).
  - For vq_20 and vq_64 there are K−1 centroids; code 0 is the invalid residue, code c ≥ 1 maps to row c−1.
  - For K ≥ 256 there are K centroids plus an extra invalid code.
  - Encode with argmax of the dot product with the unit descriptor.
- `codebooks/rvq_{2,4}x256_stages.npy`: (m, 256, 55). Stage 0 is assigned by argmax dot product; the
  later stages by L2 on the residual. Reconstruction is the sum of the stage rows, then renormalized.
- `codebooks/pq_2x256.npz`: mu, R (rows are the rotated axes grouped by sub-space), dims, C0, C1.
  Reconstruction is `concat(C_j[c_j]) @ R + mu`.
- `results/*.json`: all metrics (sub, A, B). `rates.all.json`: all entropy levels.
  `results/middle_filter.json`. The timing numbers come from the run log; no timing file was written.
- Scripts:
  - `alpha.py`: quantizers, the direct DB writer, the evaluator, the LUT engine driver
  - `fit_codebooks.py`, `run_curve.py`, `run_main.sh`, `rate.py`, `summarize.py` (prints the tables above)
  - `middle_filter.py`, `timing_test.py`, `stage1_recompute.py`
  - `cpp/` holds the LUT engine
- To reproduce: `fit_codebooks.py all <names>`, then `run_curve.py all unit asym_r0,sym_r0,asym_r1,sym_r1 <names>`,
  then `rate.py all <names>`. The per-residue code arrays (`cb/*.npz`) were deleted to save space;
  `fit_codebooks.py` regenerates them.

## What does not scale to 54M entries
- Codes: no problem. They are O(1) per residue, the model is fixed and the per-query LUT is O(K·Lq).
- The LUT memory per thread is K × Lq × 4 B. For K = 4096 at Lq = 1000 that is 16 MB, which spills out
  of L2. Use int16 or K ≤ 1024.
- The order-2 context-model estimates come from 1.95M residues. On AFDB the context models would be
  better trained, so the rates here are, if anything, pessimistic for K ≥ 1024.
