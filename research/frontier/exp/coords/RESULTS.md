# exp/coords: how few bits per residue the C-alpha trace needs

Question: if the 55-D descriptors and the 512-D Stage-1 vector are recomputed from lossy, decoded CA coordinates, and
the same coordinates are used for `--rescore3d`, how many bits per residue does the CA trace need before 0p gets worse?

Everything below is on the fixed 2,000-query subset searched against all 11,211 SCOPe40 targets. Queries are looked up
by name in the same lossy DB, so queries are lossy too (the symmetric, pessimistic setting). ROC5 is family / superfamily / fold.
Noise level: about 0.005 (95% CI half-width about 0.01).

## 1. The evaluation loop (verified)

`evallib.run_point(tag, ca_feat, ca_r3d)` runs the whole chain:
1. recompute descriptors with `zerop.features.featurize` (CA slot only, segment ids from `set.seg.bin`) and the
   Stage-1 vector with `zerop.pool.domain_vector`, using 3 to 4 worker processes with 1 BLAS thread each;
2. build the DB with `harness.make_db(feat=, tier0=, ca=ca_r3d)`;
3. run `harness.search` on the subset with and without `--rescore3d` (3 to 4 threads) and `harness.evaluate_tsv`.

| run | ROC5 with rescore | ROC5 without rescore |
|---|---|---|
| baseline files (`baseline/sub_r3d*.tsv`) | 0.899 / 0.640 / 0.215 | 0.881 / 0.596 / 0.180 |
| `orig`: unmodified coordinates through the recompute loop | **0.899 / 0.640 / 0.215** | **0.881 / 0.596 / 0.180** |

The recomputed descriptors and Stage-1 vectors are bit-identical to `set.feat.bin` / `set.tier0.bin` (max abs diff 0
on 200 domains checked), so the baseline reproduces exactly.

## 2. Cartesian rounding sweep (`s2_grid.py`)

Coordinates rounded to a grid of step q (Å) in the original PDB frame. "rmsd" is the per-atom error with no superposition
(q/sqrt(12) per axis, so q/2 overall). There is no rate here; for scale, an entropy-coded grid costs about
3*log2(q_old/q_new) bits less than the 0.001 Å lossless stream (34.4 bits/res = 4.3 B/res).

| grid q (Å) | rmsd (Å) | ROC5 with rescore | ROC5 without rescore | sf change with rescore |
|---|---|---|---|---|
| exact | 0 | 0.899 / 0.640 / 0.215 | 0.881 / 0.596 / 0.180 | 0 |
| 0.01 | 0.005 | 0.898 / 0.639 / 0.216 | 0.880 / 0.597 / 0.180 | -0.001 |
| 0.03 | 0.015 | 0.899 / 0.638 / 0.217 | 0.882 / 0.596 / 0.179 | -0.002 |
| 0.1 | 0.05 | 0.898 / 0.637 / 0.214 | 0.881 / 0.595 / 0.179 | -0.003 |
| 0.2 | 0.10 | 0.897 / 0.639 / 0.217 | 0.880 / 0.594 / 0.179 | -0.001 |
| 0.3 | 0.15 | 0.898 / 0.634 / 0.213 | 0.880 / 0.591 / 0.177 | -0.006 |
| 0.5 | 0.25 | 0.892 / 0.627 / 0.212 | 0.875 / 0.581 / 0.175 | -0.013 |
| 1.0 | 0.50 | 0.873 / 0.598 / 0.191 | 0.856 / 0.555 / 0.159 | -0.042 |
| Foldseek (reference) | | 0.860 / 0.580 / 0.146 | | |

Split test (exact coordinates for one stage, rounded for the other) was only run at q = 0.1 Å
(gridF_0.1: rounded descriptors, exact rescoring: 0.898 / 0.637 / 0.213, i.e. the same as grid_0.1). The coarse-grid splits were
dropped when the plan changed. The comparison of the with- and without-rescoring columns above answers the question
indirectly: the without-rescoring loss (descriptors only) is as large as the with-rescoring loss, so rescoring adds no extra sensitivity.

Reading: up to 0.10 Å rmsd nothing measurable happens. At 0.15 Å superfamily starts to slip (-0.006, at the noise edge).
At 0.25 Å the loss is real (-0.013 sf). At 0.50 Å everything drops by 0.02 to 0.04, but the result is still above Foldseek
on all three levels. Without rescoring the descriptors alone lose about the same amount (-0.005 at 0.15 Å, -0.015 at 0.25 Å,
-0.041 at 0.5 Å), so the limiting factor is the descriptors, not lDDT/TM.

## 3. Real codecs (`codec.py`, `codec2.py`, `s3_codec.py`)

All codecs are **closed-loop predictive**: atom i (i >= 3) is coded in the local frame of the three previously *decoded*
atoms, e1 = unit(c-b), n = unit((b-a) x e1), m = n x e1. The true position is expressed in that frame, quantized, and
placed by the decoder, so the error of every atom is its own quantization error and nothing drifts.

Side information, all included in bits/res:
- entry start: atom 0 at the origin, atom 1 on +x, atom 2 in the xy plane. The rigid motion is free because
  descriptors, lDDT and TM-score are invariant to it, which saves the absolute position and orientation. Cost: r1, (theta2, r2)
  in Elias-gamma codes, about 7 to 8 bits/entry (0.04 b/res);
- segment breaks: break count per entry (gamma) + log2(L) per break position (0.023 b/res) + the jump vector on a
  delta-step grid in the local frame (0.03 to 0.04 b/res);
- not included in b/res, per entry: the entropy-coder flush (about 2 to 4 bytes with rANS/range coding) and L (already in meta).

Rate = ideal adaptive-arithmetic code length -log2 P under a **static context model trained on the other half** of the
domains (two-fold cross coding: even-indexed entries coded with the model from odd ones and vice versa, so every
entry's rate is out-of-sample). A range coder adds < 0.01 bit/symbol to this. The model is stored once per database.

Quantizers tried:
- (a) `SphQ(delta)`: near-equal-area cells of size ~delta on the 3.8 Å sphere in (alpha = 180° - virtual bond angle,
  phi = virtual dihedral), plus a bond-length symbol on a delta grid. This is the "fixed 3.8 Å + two angles + small
  bond correction" design, with a bond symbol that costs 0.003 to 0.03 b/res once RDO is on.
- (b) `VQ(K)`: k-means codebook of K points of the next-atom position in the local frame (fitted on the training half),
  either fixed rate (log2 K bits) or entropy coded with an order-1 count context.
- (c) context models: P(cell | bucket of the previous decoded (alpha, phi), 10° x 20°), plus the 60° phi class of the residue
  before (order 2), optionally the amino-acid class (G / P / other) of residue i. Densities are smoothed continuous
  histograms (1.5° x 2°, Gaussian blur, back-off order2 -> order1 -> marginal) integrated over each cell.
- (d) RDO and lookahead: choose the candidate (3x3 neighbouring angle cells x 3 bond cells) that minimizes
  |err|^2 + lambda * bits, with lambda = kappa * delta^2; **beam / trellis search** over B = 8 partial decodings per entry;
  **ECVQ re-estimation** (3 passes, re-fitting P(cell|ctx) on the cells the RDO encoder actually chose);
  a bond-vector-error term (mu) to correlate consecutive errors; a long-history predictor that rotates the cell grid so
  that the predicted direction becomes the zero symbol.

### 3a. Rate-distortion on the held-out half (no search), delta = 0.8 Å unless noted

| variant | bits/res | rmsd (Å) |
|---|---|---|
| greedy, kappa 0 (nearest cell), delta 0.6 | 6.40 | 0.291 |
| greedy RDO kappa 0.2, delta 0.6 | 5.69 | 0.324 |
| beam 4, RDO kappa 0.2, delta 0.6 | 5.46 | 0.289 |
| greedy RDO kappa 0.2 | 5.09 | 0.433 |
| + order-1 context only (no i-2 class) | 5.19 | 0.428 |
| + amino-acid class context | 5.05 | 0.437 |
| + long-history predictor (rotated cells) | 5.34 | 0.430 |
| beam 8, RDO kappa 0.2 | 4.84 | 0.374 |
| beam 8 + ECVQ x3 | **4.59** | 0.396 |
| beam 8 + ECVQ x3, kappa 0.5 | 4.11 | 0.521 |
| beam 8 + ECVQ x3 + bond term mu=1 | 4.78 | 0.396 (bond-vector err 0.38 vs 0.46) |
| beam 8, kappa 0.2, delta 1.2 | 4.16 | 0.557 |
| VQ K=256, fixed rate | 7.94 | 0.289 (max dev 6.5) |
| VQ K=1024, fixed rate | 9.91 | 0.157 |
| VQ K=4096, fixed rate | 11.89 | 0.106 |
| VQ K=256, entropy coded, RDO | 5.70 | 0.451 |
| VQ K=1024, entropy coded, RDO | 7.55 | 0.230 |
| VQ K=4096, entropy coded, RDO | 9.68 | 0.141 |

Findings:
- An entropy-coded sphere quantizer beats VQ clearly (VQ needs about 1.5 to 3 more bits for the same rmsd, and has large
  maximum errors at chain irregularities).
- Beam search plus ECVQ re-estimation is the largest single gain: about 0.5 bit/res over greedy at equal rmsd.
- Context beyond the previous residue helps little: the i-2 class gives 0.1 bit and amino acids 0.04 bit. The long-history
  predictor made things *worse* (+0.25 bit), because rotating the grid to the predicted direction destroys the
  asymmetric shape of the context density, and a linear predictor averages bimodal outcomes.
- Where the bits go (delta 0.8, greedy): helix-continuation contexts (19% of residues) still cost 3.4 bits and the rest 5.5 bits.
  At low rate the closed loop feeds the decoded atoms' error (about 0.4 Å) into the frame, which rotates the frame by about 9°
  and spreads even ideal helix steps over several cells. That is the main inefficiency of closed-loop local-frame coding at
  coarse rates, and the reason the rate falls only slowly with rmsd (about 1 bit per halving of rmsd instead of 2).

### 3b. Search accuracy of the real codec (beam 8, RDO kappa 0.2, ECVQ x3, order-2 density context)

Two-fold cross coded (each half coded with the model trained on the other half), all 11,211 entries; bits/res
includes start atoms, breaks and segment positions (the per-entry coder flush is excluded, see section 6). The sph:0.2 point
(7.84 b/res, rmsd 0.113) was encoded but not searched.

| delta (Å) | bits/res | B/res | rmsd (Å) | max dev (Å) | ROC5 with rescore | ROC5 without rescore |
|---|---|---|---|---|---|---|
| stock (exact float32) | 96 | 12 | 0 | 0 | 0.899 / 0.640 / 0.215 | 0.881 / 0.596 / 0.180 |
| 0.3 | 6.72 | 0.840 | 0.161 | 0.59 | 0.899 / 0.639 / 0.216 | 0.882 / 0.594 / 0.178 |
| 0.37 | 6.21 | 0.776 | 0.194 | 0.69 | 0.898 / 0.636 / 0.214 | 0.881 / 0.591 / 0.181 |
| 0.45 | 5.76 | 0.720 | 0.232 | 0.85 | 0.898 / 0.633 / 0.213 | 0.881 / 0.590 / 0.176 |
| 0.6 | 5.12 | 0.641 | 0.304 | 1.19 | 0.898 / 0.630 / 0.214 | 0.879 / 0.587 / 0.177 |
| 0.8 | 4.59 | 0.574 | 0.396 | 1.43 | 0.894 / 0.629 / 0.207 | 0.876 / 0.585 / 0.170 |
| Foldseek 3Di+AA (reference, other query set) | | 8.67 total | | | 0.860 / 0.580 / 0.146 | |

Coordinates-only store (`--aa-weight 0`, so no amino acids are used in Stage 2; `s4_aa0.py`):

| coordinates | bits/res | ROC5 with rescore | ROC5 without rescore |
|---|---|---|---|
| exact | 96 | 0.892 / 0.633 / 0.214 | 0.870 / 0.581 / 0.177 |
| sph 0.3 | 6.72 | 0.892 / 0.631 / 0.214 | 0.870 / 0.580 / 0.176 |
| sph 0.8 (0.57 B/res) | 4.59 | 0.888 / 0.623 / 0.205 | 0.863 / 0.570 / 0.168 |

The codec beats Cartesian rounding at equal rmsd: rmsd 0.16 (sph 0.3) loses nothing, while grid 0.3 (rmsd 0.15) already
loses 0.006 sf; rmsd 0.40 (sph 0.8) loses 0.011 sf, while grid 0.5 (rmsd 0.25) loses 0.013. The closed loop and the RDO keep
consecutive errors smaller and more correlated (bond-vector error 0.20 Å at sph 0.3, against about 0.21 to 0.30 for grid rounding).

## 4. Answer

- **No measurable loss: 6.2 to 6.7 bits/res (0.78 to 0.84 B/res).** sph 0.3 at 6.72 b/res gives 0.899 / 0.639 / 0.216
  with rescoring and 0.882 / 0.594 / 0.178 without, the same as stock (0.899 / 0.640 / 0.215; 0.881 / 0.596 / 0.180).
  sph 0.37 at 6.21 b/res gives 0.898 / 0.636 / 0.214 (-0.004 sf, inside the noise). That is **5.1 to 5.5x smaller than our lossless
  4.3 B/res** and 7x smaller than upstream's 6 B/res. **Best design point: sph delta 0.3-0.37, beam 8, RDO kappa 0.2, ECVQ x3.**
- **4.6 to 5.8 bits/res: small losses at the noise edge.** sph 0.45 / 0.6 / 0.8 (5.76 / 5.12 / 4.59 b/res) lose 0.007 / 0.010 / 0.011
  superfamily and up to 0.008 fold, so about 1 sigma. 4.6 b/res is 0.57 B/res.
- **Foldseek level is not reached anywhere in the tested range.** Even grid rounding at 0.5 Å rmsd (about 3.5 to 4 b/res by
  extrapolating the codec curve) still gives 0.873 / 0.598 / 0.191, above Foldseek's 0.860 / 0.580 / 0.146. The rate at which
  0p falls to Foldseek level is therefore below about 4 b/res; I did not get there with the codec.
- **Coordinates-only store under 1 byte/residue:** with `--aa-weight 0` and 6.72 b/res coordinates, accuracy is
  0.892 / 0.631 / 0.214 (with rescore). That equals exact coordinates with aa-weight 0 (0.892 / 0.633 / 0.214), and is -0.007 / -0.009 / -0.001
  against stock with amino acids. So dropping the amino acids costs about 0.007 to 0.009, and the lossy coordinates cost nothing on top.
- Total per-residue store for 0p at the best point: 0.84 B/res coordinates (+ about 0.5 B/res amino acids if wanted) + per entry
  the Stage-1 vector (recomputed, so 0) and a few bytes of header. The 55-D descriptors and the 512-D vector are recomputed
  from the decoded coordinates.

## 5. Decode and re-featurize cost (measured: reference Python; estimated: C++)

- **Decode** (`t_decodespeed.py`, 1 thread, reconstruction from the per-residue local vectors, i.e. after symbol lookup;
  entropy decoding excluded): batched numpy over all entries **4.3M res/s**; one entry at a time in pure Python 27.6k res/s.
  Reconstruction matches the encoder's decoded coordinates to 3e-8 Å. In C++ a per-entry decode (2 cross products + 1 table
  lookup + 1 rANS step per residue) is estimated at 30 to 60 ns/res, i.e. 15 to 30M res/s per thread. Decoding is negligible.
- **Descriptor recompute** (`t_featspeed.py`, 1 thread, reference Python): featurize 60.8k res/s, pool 58.7k res/s,
  both **29.9k res/s = 33 µs/res** (load 9.7; under load 42 it was 19.6k res/s). With 4 processes the whole set (1.95M residues)
  took 40 s.
- At search time every shortlisted candidate must be decoded and re-featurized: 1000 candidates x 268 res (AFDB mean)
  = 268k residues per query. The reference needs 9 to 14 CPU-seconds per query for that, about 50x the cost of the stock
  search itself (46.5 s for 2000 queries on 8 threads = 0.19 thread-s per query). To keep re-featurization at or below
  the search cost, a C++ featurizer must reach about **1.5M res/s per thread** (268k res in 0.19 s). The existing
  bit-exact port in `cpp/zerop_compact.cpp` (`featurize_batch`, SGEMM pooling) is the path for this; not run here.
- Decoding the codec is cheap: per residue one frame construction (2 cross products), one table lookup and a range-decoder
  step, estimated 30 to 60 ns in C++ (> 10M res/s), so decoding is negligible next to featurization.
- Encoding is not cheap in the Python prototype: beam 8 + ECVQ training takes about 4 min per configuration for 1.95M
  residues on 1 thread. For 54M x 268 = 14.5G residues that is about 500 CPU-hours in Python; a C++ encoder is
  estimated at 10 to 30 CPU-hours. Encoding is a one-time cost.
- Determinism caveat: the decoder must reproduce the context buckets exactly. In a C++ port, compute the context from
  integer cell indices, not from arccos/atan2 of floats, so encoder and decoder never disagree at a bucket boundary.

## 6. Per-residue vs per-entry costs, and 54M entries

- Per residue: the angle symbol (all of the rate except about 0.1 b/res), bond symbol (0.003 to 0.03 b/res),
  break jumps (0.03 to 0.04 b/res, only where chains break).
- Per entry: start atoms about 7 to 8 bits, segment-break header 1 bit + log2(L) per break, entropy-coder flush 16 to 32 bits
  (the largest per-entry item: 0.06 to 0.12 b/res at L = 268; it can be shared by coding entries in small blocks, at
  the cost of decoding a block per candidate). No absolute position or orientation is stored.
- Per database: the static context tables, about 9 MB at delta 0.3 as 16-bit frequencies (n_ctx 2,275 x 2,018 cells);
  about 1 MB at delta 0.8. Negligible at 54M entries. They can be trained on any subset.
- What breaks at 54M: nothing in the format. The Python encoder (see above) and the Python featurizer at search time
  do not scale; both need the C++ path.

## 7. AFDB-style predicted structures (not measured)

I could not test this. The scripted AFDB download was blocked in this environment, and only about 6 AFDB files exist
locally, too few to measure. Expectation, not measured: confident AFDB regions are more regular than crystal structures
(idealized helix and strand geometry, no coordinate noise from refinement), so the per-residue symbol cost there should be
lower, especially at fine delta, where experimental coordinate noise (about 0.1 to 0.2 Å) is what the coder pays for. Low-pLDDT
regions (common in AFDB: extended "spaghetti" and ribbon-like loops) are smooth but non-protein-like, so a context model
trained on PDB will price them poorly. Training the tables on AFDB itself would fix that. AFDB entries are longer
(268 vs 174), so the per-entry costs matter less.

## Skipped or not finished (time box)

- Grid split runs (exact descriptors with coarse rescoring and the reverse) at 0.3 to 1.0 Å: only q = 0.1 was run.
  The coordinator later dropped plain grid runs.
- mu bond-regularisation and fixed-rate VQ were dropped from the search evaluation (held-out RD only, section 3a).
- Codec points below 4.5 b/res (delta 1.2 to 2), so the rate where 0p falls to Foldseek level is not located.
- Real range coder: the rates are ideal code lengths under the static model. A range or rANS coder adds < 0.01 b/symbol + per-entry flush.
- Queries were lossy too (symmetric). A full-precision query against lossy targets was not run (it should be no worse).
- All-query ("all") runs for finalists.
- AFDB measurement (download blocked, see section 7).

## Decoded coordinate set (best rate)

`exp/coords/decoded/c_sph_0.3_0.2_b8_e3.npz` (6.72 b/res, rmsd 0.161 Å, no loss). `D` is an object array of 11,211 (L, 3)
float64 CA arrays in the original PDB frame and `set.names.txt` order; `info` is a JSON string with the rate breakdown.
Also kept: `decoded/c_sph_0.8_0.2_b8_e3.npz` (4.59 b/res). Load with `np.load(path, allow_pickle=True)`, and read `z["D"]` once
(every access re-reads the object array).

## Files

- `evallib.py`: evaluation loop. `s1_baseline.py`: baseline check. `s2_grid.py`: grid sweep.
- `codec.py`: quantizers, context/density models, greedy encoder, beam encoder (v1). `codec2.py`: unified
  greedy/beam encoder with predictor, bond term, and ECVQ training. `s3_codec.py`: two-fold cross coding + evaluation.
- `s4_aa0.py`: coordinates-only (`--aa-weight 0`) runs. `t_decodespeed.py`: decode speed.
- `t_lambda.py`, `t_pred.py`, `t_ctxbits.py`, `t_featspeed.py`: held-out RD tests and analyses.
- `results/*.json`: every number above (`grid_*`, `orig`, `c_*` search results; `code_c_*` codec rates; `t_*` held-out RD).
- `logs_*.txt`: console logs.
