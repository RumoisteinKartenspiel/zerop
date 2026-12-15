# Frontier plan: a smaller, faster, more accurate 0p

Status: 2026-12-14. Research notes and plan, not a description of shipped code.
Reports, scripts and logs behind every number are archived in `research/frontier/` (see its README).
Nothing below is implemented in this repository yet except the existing `zerop_compact` store.
All numbers come from one day of experiments on SCOPe40 and were not re-tested before this note was written.

## Goal

A GPU search tool on the 0p scoring idea that is at once the most compact, the fastest and the most
accurate, and that the upstream roadmap (native 6 B/res delta-int16 coordinates, descriptors recomputed
on the fly, 1024 B/entry fp16 Stage-1 vectors) cannot reach without changing its design.

## How the numbers were obtained

- Data: SCOPe40, 11,211 domains, 1,949,312 residues, mean length 174. Foldseek benchmark protocol:
  ROC5 at family / superfamily / fold level and pooled sensitivity at 1 / 5 / 10 % FDR.
- Most runs use a fixed 2,000-query subset; the three key rows were confirmed on all 11,211 queries.
- Parameters were chosen on one half of the superfamilies (A) and reported on the other half (B) where noted.
- The new pipeline was **emulated**: shortlists were computed in Python and passed to the stock CPU engine
  with `--cands-tsv`; databases were rebuilt from decoded lossy coordinates but still stored descriptors.
- All timings are CPU engine seconds (user+sys), single runs on a heavily loaded machine (about ±15 %).
  They exclude the Stage-1 scan and the recomputation of descriptors. **No GPU measurement exists yet.**

## Major findings

### 1. The shortlist is the accuracy bottleneck, not the scoring

| Stage-1 shortlist (stock cosine) | ROC5 fam / sf / fold |
|---|---|
| none (all pairs) | 0.932 / 0.703 / 0.244 |
| 2000 | 0.920 / 0.672 / 0.231 |
| 1000 (stock) | 0.899 / 0.640 / 0.215 |
| 300 | 0.852 / 0.557 / 0.181 |

Stage 1 loses about 30 % of superfamily-level positives before any alignment runs. Positives that reach
Stage 2 and are still missed score below the top false positives on every component, so no rescoring
formula rescues them. Changing exponents, engine parameters, or adding learned re-rankers gave nothing
on held-out superfamilies: the published settings sit at a flat optimum.

### 2. A 66-byte Stage-1 index beats the 1024-byte one

- **Hubness correction (CSLS):** rank by `sim(q,t) − 0.5·r_t`, with `r_t` the mean similarity of `t` to its
  200 nearest database entries (2 B/entry). Held-out half B at shortlist 1000: 0.912 / 0.659 / 0.249
  against stock 0.894 / 0.641 / 0.231. `r_t` estimated from a 2 % sample correlates 0.97 with the exact value.
- **Sign bits:** 511 sign bits of the 512-D vector after an unsupervised rotation (ITQ), 64 B/entry, with
  CSLS: 0.917 / 0.661 / 0.232 at shortlist 1000. 256 bits (32 B): 0.913 / 0.658 / 0.232.
  PCA, PQ, OPQ and residual quantisers were all worse at equal size.
- **Two-step with residue-code histograms:** sign bits pick a pool M; the pool is re-ranked by a fusion of
  the sign-bit score and cosine of centred sqrt-frequency histograms of a 256-letter descriptor alphabet
  (single codes and code pairs at lag 1 and 2). M=5000, K=1000 gives 0.928 / 0.685 / 0.240, within
  0.004 / 0.018 / 0.004 of no prefilter. The codes are derived from coordinates, so they cost no storage.

### 3. Coordinates are the only per-residue data that needs storing

Descriptors and Stage-1 vectors recomputed from decoded coordinates are bit-identical to stored ones when
the coordinates are exact. With a closed-loop lossy codec (sphere quantiser in the local frame of the
previously decoded atoms, context model):

| bits/res (ideal) | RMSD Å | ROC5 with rescoring |
|---|---|---|
| exact | 0 | 0.899 / 0.640 / 0.215 |
| 6.72 | 0.16 | 0.899 / 0.639 / 0.216 |
| 6.21 | 0.19 | 0.898 / 0.636 / 0.214 |
| 5.76 | 0.23 | 0.898 / 0.633 / 0.213 |
| 4.59 | 0.40 | 0.894 / 0.629 / 0.207 |

No measurable loss down to about 6.2 bits/res. The limit is descriptor drift, not lDDT/TM.
A first C++ implementation with a real rANS coder (unfinished, unreviewed) wrote streams of
0.86 B/res at 0.16 Å (beam 8) and 0.91 B/res at 0.19 Å (greedy, about 1.2 M residues/s per thread),
plus 0.024 B/res of index and a 0.5 to 1.1 MB model table, on held-out entries.

Amino acids cost 4.16 to 4.19 bits/res under any context and are nearly independent of structure.
Dropping them (`--aa-weight 0`) costs about 0.008 superfamily ROC5 and 0.01 to 0.02 sensitivity at fixed FDR.

### 4. Most pairs do not need 3D rescoring

The engine's existing gate (`--gate-mode sqrt_minl --gate-thresh 43.3`) skips rescoring for about 75 % of
pairs with no measurable loss (0.898 / 0.637 / 0.214) and about a third less CPU. At 90 % skipped accuracy
starts to fall. The gate mode does not matter, only the fraction. Dividing each score by `Lq^0.25` leaves
ROC5 unchanged and raises sensitivity at 1 / 5 / 10 % FDR by about 0.04 / 0.02 / 0.02.

### 5. The combined pipeline, all 11,211 queries

| Design | B/res at L=174 / 268 | ROC5 fam / sf / fold | sens@FDR 1/5/10 | engine CPU-s |
|---|---|---|---|---|
| Stock 0p (upstream planned format, fp16 Stage-1) | 12.9 / 10.8 | 0.887 / 0.622 / 0.204 | 0.221 / 0.394 / 0.452 | 2000 |
| Lossy coords 0.84 B/res + amino acids, ITQ-511 + CSLS + two-step, K=1000, gate | 1.76 / 1.63 | 0.912 / 0.664 / 0.227 | 0.222 / 0.405 / 0.467 | 850 |
| Lossy coords 0.72 B/res, no amino acids, same index | 1.11 / 0.97 | 0.902 / 0.653 / 0.225 | 0.202 / 0.390 / 0.454 | 907 |

On the 2,000-query subset the same design with a shortlist of 300 matched stock ROC5
(0.905 / 0.639 / 0.226) at 63 against 361 engine CPU-seconds.

### 6. Reference points (2,000-query subset, CPU)

| Method | B/res at L=174 | ROC5 fam / sf / fold |
|---|---|---|
| Stock 0p with rescoring | 78.3 | 0.899 / 0.640 / 0.215 |
| Stock 0p + upstream `.ca_d16` (6.07 B/res coordinates) | 72.3 | identical hits |
| Current `zerop_compact` store | 7.95 | identical by design |
| Foldseek default 3Di+AA | 2.5 (8.7 with CA) | 0.876 / 0.597 / 0.154 |
| Foldseek exhaustive | same | 0.910 / 0.630 / 0.171 |

At 54 M entries the upstream plan is about 161 GB, 55 GB of it Stage-1 vectors.
A 68 B/entry index is about 3.7 GB; the whole database at 1.6 B/res is about 23 GB (arithmetic, not built).

## Dead ends (do not retry without a new idea)

- Residue-code alphabets as the stored representation: no codebook up to 26 bits/res reaches stock without
  rescoring, and rescoring needs coordinates anyway.
- Joint structure + amino-acid codes in one byte: worst result of all (0.789 / 0.409 / 0.075).
- Supervised re-rankers on per-hit features: overfit to training superfamilies.
- Neighbourhood re-ranking on the database hit graph: largest ROC5 gain (+0.008 / +0.025 / +0.032) but needs
  an all-against-all search and about 500 B/entry.
- Vector quantisation of coordinates; long-history predictors; amino-acid context for coordinates.
- Engine parameter tuning; fp32 descriptors (identical to int8).

## Reflection: what is weak in this evidence

1. **Scale.** On SCOPe40 a shortlist of 1000 is 9 % of the database and a pool of 3000 is 27 %.
   At 54 M entries they are 0.002 % and 0.006 %. Every shortlist result is optimistic, and sign-bit recall
   at that scale is unmeasured. This is the largest risk to the whole design.
2. **Emulation.** No part of the new pipeline exists as engine code. Timings omit descriptor recomputation
   (about 30,000 residues/s in the Python reference) and the Stage-1 scan.
3. **CPU only.** The target engine is CUDA. The best CPU operating point may be wrong on GPU:
   if alignments are cheap there, a much larger shortlist could buy most of the remaining accuracy.
4. **Sizes.** The 0.72 and 0.84 B/res figures are ideal code lengths from the Python prototype; the C++ coder
   is unfinished. Rates were measured on SCOPe40 domains only; AlphaFold models may differ.
5. **Tuning.** Histogram mix weights were picked from six tries on the subset; CSLS `k` and weight were not
   retuned per representation. Half-B results agree with the subset, but an independent benchmark is needed.
6. **Not identical to stock.** Unlike `zerop_compact --exact`, this design changes the ranking. That is the
   point, but it needs its own validation rather than a parity test.
7. **Conflicting speed evidence** for a code-lookup kernel (2.3× in one implementation, about 1× in another);
   dropped, since the plan is GPU-only.

## Next questions, in order

1. **GPU baseline.** Where does `sw_fast_0p_gpu` spend time on SCOPe40 and how does it scale with shortlist
   size? Does it support `--cands-tsv`, the gate and `--rescore3d`? What is the throughput of the
   `zerop_compact --gpu` featuriser? **Done 2026-12-15 on an A40:** see `research/frontier/exp/gpu_a40/RESULTS.md`. Time is linear in
   shortlist size, 3D rescoring is two thirds of GPU time, the GPU engine has no gate and no stock `--cands-tsv`.
2. **AFDB-scale recall.** Sign bits + CSLS on a sample of at least a few million AFDB entries:
   recall of the full-precision top hits against pool size, and whether `r_t` from a sample holds.
3. **Native sign-bit index + CSLS + gate + length calibration** in the GPU engine (XOR/popcount scan).
   Smallest change, largest gain, works on the existing lossless store.
4. **Search from the compact store on GPU:** decode coordinates and recompute descriptors for shortlisted
   entries only. Target about 1.5 M residues/s to stay at stock search cost.
5. **Finish the lossy codec:** real file sizes, bit-exact CPU/GPU decode (closed-loop drift is fatal),
   encoder fast enough for AFDB, rates on AlphaFold models.
6. **Two-step histogram re-ranking on GPU**, including how to obtain `r_t` for the fused score at scale.
7. **Modes.** One database; a search flag for fast (shortlist about 300) and sensitive (1000 or more);
   an optional build without amino acids.
8. **Independent benchmark** beyond SCOPe40, and a GPU comparison against Foldseek GPU and upstream.

## Open design questions

- Can the gap to "no prefilter" (0.932 / 0.703 / 0.244) be closed on GPU by a very large pool scored with a
  cheap ungapped or banded pass before full alignment?
- Is 0.5 B/res of amino acids better spent on finer coordinates? At equal total size, which is more accurate?
- Can the model tables and the ITQ rotation be fixed once (trained on a reference set) so databases need no
  per-database training?
- Does a stricter gate become free once the shortlist is better?
