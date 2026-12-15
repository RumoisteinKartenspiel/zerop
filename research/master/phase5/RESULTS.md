# h_codec: phase 5, lossy C-alpha codec for the compact zerop database (helper report, 2026-12-15)

**Verdict (gate: <= 1.8 B/res at L=268 incl. index and names, ROC5 within 0.003, search time within 15 %):**
size and accuracy pass at **delta 0.37, beam 8** (1.788 B/res incl. a 128 B/entry index; ROC5 TEST
-0.0004 / -0.0017 / -0.0007 fam/sf/fold vs stock, point estimates; the superfamily 95 % CI reaches -0.0040), and with
more margin at **delta 0.45 with the Stage-1 index computed from the exact coordinates at build time** (1.735 B/res;
-0.0007 / -0.0027 / -0.0019). Decode is bit-exact CPU = GPU on all 11,211 SCOPe40 entries and 150,000 AFDB entries.
Search time on a DB rebuilt from decoded coordinates is unchanged (111-115 s vs 112-117 s stock), but recomputing
descriptors from the store *per query* would cost about 4x the search (section 8): that part of the gate is open.
Keep amino acids (dropping them costs -0.006 ROC5); do not store 3Di.

Everything here is **measured** unless marked *estimate*. Fitted parts (context densities, ECVQ tables, amino-acid
tables) were fitted on **SCOPe40 DEV-fold domains** (3,388) for every SCOPe number, and on **30,000 AFDB entries
disjoint from the AFDB test set** for every AFDB number. SCOPe rates/rmsd are on the **7,814 TEST-fold domains**;
AFDB rates/rmsd on **150,000 AFDB50-sample entries** (index % 50 == 0 of the 7.5 M sample; mean L 261.6).
Machine: AMD EPYC 7643 (shared, load 25-90 during the runs, so CPU speeds are lower bounds), NVIDIA A40 (GPU 6).

## 1. Method (what the C++ codec does)

Port of the Python prototype (`research/frontier/exp/coords`, sph quantizer + order-2 density context + RDO + beam +
ECVQ) to C++, with an integer-only decoder.

- **Closed-loop prediction.** Atom i >= 3 is coded in the local frame of the three previously *decoded* atoms
  (e1 = unit(c-b), n = unit((b-a) x e1), m = n x e1). The true position is quantized on near-equal-area (alpha, phi)
  cells of the 3.8 A sphere (cell size delta) plus a bond-length symbol (step delta, +-2 A). No drift.
- **Entry start:** atom 0 at the origin, atom 1 on +x (radius symbol, Elias gamma), atom 2 in the xy plane (ring
  index + radius). The rigid motion is not stored (descriptors, lDDT, TM are invariant). Segment breaks: count +
  positions (ceil(log2 L) bits each) + jump vector on a delta grid in the local frame (signed gamma).
- **Entropy coding:** one rANS stream per entry (ryg_rans byte-wise, 32-bit state, 16-bit frequencies, 4-byte flush).
  The cell symbol is coded as ring | ctx then phi | (ring, ctx) (same information as the joint, but far less
  frequency-floor loss with 16-bit tables); ctx = 18x18 bucket of the previous residue's cell x 60-degree phi class of
  the residue before (325 x 7 = 2,275 contexts). Bond symbol: static marginal. Gamma/raw bits go through the same
  rANS stream as uniform symbols.
- **Amino acids (optional, kept by default):** coded after the coordinates with a context made from the *decoded*
  virtual dihedrals of residues i+1 and i+2 (19 x 19 contexts): 3.99 bits/res on SCOPe TEST vs 4.17 order-0
  (`py/aa_entropy.py`). Exact (lossless) amino acids; non-standard letters via an escape + raw byte.
- **Encoder:** RDO J = sum |err|^2 + lambda * bits, lambda = 0.2 delta^2, 3x3 cells x 3 bond candidates per state,
  beam search over B partial decodings (B = 1 is greedy). Distortion is evaluated in the local frame, the kept
  candidates are placed exactly with the integer decoder arithmetic, so the encoder's reconstruction *is* the decoder's.
- **Integer-only decoder** (`src/zgeom.h`, one function `zg::decode_entry_v` compiled for both CPU and CUDA):
  coordinates int64 in Q10 (1/1024 A), frame axes Q14; normalization by an exact integer floor-sqrt and truncating
  integer division with explicit rounding; placement by integer multiply + rounding shift. Cell directions (Q14),
  radii (Q10), context tables and frequencies are stored as integers in the model file, so no libm call is on the
  decode path. Decoded coordinates are exactly representable as float32 (Q10 / 1024).
- **Model training** (`py/zmodel.py`, uses the prototype's `DensityModel` / `refine_with_counts`): uniform model ->
  greedy statistics from the C++ encoder -> smoothed density P(cell | ctx) (2 passes) -> 3 ECVQ passes
  (re-estimate from the cells the RDO encoder picked) -> 16-bit quantization (every symbol >= 1, largest remainder).
  Training takes 6 s (SCOPe DEV) to 30 s (AFDB 30k).

## 2. File formats (store = per database; model = per database or shipped with the tool)

- `PREFIX.zcd`: concatenated per-entry rANS payloads (header symbols, residue symbols, amino acids; 4-byte final state).
- `PREFIX.zci`: "ZCI1", u32 n, u8 has_aa, u32 n_checkpoints, per 64 entries a 40-bit payload offset + 40-bit varint
  stream offset, then per entry varint L + varint payload length (3.7 B/entry).
- `PREFIX.znm`: "ZCN1", u32 n, u32 block offsets, zstd-19 blocks of 256 newline-separated names (1.9 B/entry SCOPe,
  5.0 B/entry AFDB).
- `MODEL.zcm` ("ZCM1"): delta, nA, ncell, nr, ring sizes/offsets, Q14 cell directions, Q10 radii, context bucket
  tables, cumulative frequencies (ring|ctx, phi|ring,ctx, bond, aa|ctx). 12.7 MB raw / 2.0 MB zstd at delta 0.37
  (19.2 MB at 0.3, 8.7 MB at 0.45). Not counted per entry (shared by a whole database; at 54 M entries < 0.001 B/res).
- Decoder output: zerop `coords.bin` (canonical frame) and optionally an int32 segment-id file.

## 3. Rates (actual file sizes) and rmsd

`results/rates.csv` (generated by `py/collect.py`); bits/res columns are ideal code lengths under the quantized
16-bit model (what rANS pays), `zcd` is the **actual** payload file size. Per-entry bytes = 4 (flush) + side info
(start atoms, break header) + `.zci` + `.znm`. **B/res @268** = per-residue part + per-entry bytes / 268.
Gate column: B/res@268 with amino acids + 128 B/entry index (0.478 B/res) <= 1.8.

| set | point | rmsd A | coord bits/res | aa bits/res | zcd bits/res (actual) | B/entry fixed | B/res@268 coords+aa+names+offsets | without aa | + 128 B index | <= 1.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| SCOPe TEST | delta 0.30 beam 8 | 0.164 | 6.78 | 3.99 | 10.93 | 11.0 | 1.375 | 0.877 | 1.853 | no |
| SCOPe TEST | delta 0.37 beam 8 | 0.197 | 6.26 | 3.99 | 10.41 | 11.0 | 1.310 | 0.812 | 1.788 | yes |
| SCOPe TEST | delta 0.41 beam 8 | 0.217 | 6.01 | 3.99 | 10.16 | 10.9 | 1.279 | 0.780 | 1.757 | yes |
| SCOPe TEST | delta 0.45 beam 8 | 0.236 | 5.80 | 3.99 | 9.96 | 10.9 | 1.254 | 0.755 | 1.731 | yes |
| SCOPe TEST | delta 0.60 beam 8 | 0.309 | 5.16 | 3.99 | 9.32 | 10.8 | 1.174 | 0.675 | 1.652 | yes |
| SCOPe TEST | delta 0.37 greedy | 0.237 | 6.66 | 3.99 | 10.82 | 11.0 | 1.361 | 0.862 | 1.839 | no |
| SCOPe TEST | delta 0.37 beam 8, AFDB-fitted model | 0.187 | 6.46 | 4.01 | 10.63 | 11.0 | 1.337 | 0.837 | 1.815 | no |
| AFDB 150k | delta 0.30 beam 8 | 0.154 | 6.65 | 4.00 | 10.76 | 13.9 | 1.376 | 0.877 | 1.854 | no |
| AFDB 150k | delta 0.37 beam 8 | 0.187 | 6.13 | 4.00 | 10.23 | 13.9 | 1.311 | 0.811 | 1.788 | yes |
| AFDB 150k | delta 0.41 beam 8 | 0.206 | 5.90 | 4.00 | 10.00 | 13.7 | 1.282 | 0.782 | 1.760 | yes |
| AFDB 150k | delta 0.45 beam 8 | 0.225 | 5.70 | 4.00 | 9.80 | 13.7 | 1.257 | 0.757 | 1.735 | yes |
| AFDB 150k | delta 0.60 beam 8 | 0.297 | 5.07 | 4.00 | 9.18 | 13.7 | 1.179 | 0.678 | 1.656 | yes |
| AFDB 150k | delta 0.37 greedy | 0.226 | 6.40 | 4.00 | 10.50 | 13.9 | 1.345 | 0.845 | 1.822 | no |
| AFDB 150k | delta 0.37 beam 8, SCOPe-DEV model | 0.209 | 6.40 | 4.04 | 10.55 | 13.9 | 1.350 | 0.845 | 1.828 | no |

Where the bits go (AFDB delta 0.37, beam 8): cell 5.94, bond 0.15, start/break header 0.036, jumps 0.0001,
amino acids 4.00 bits/res; rANS coding loss vs the ideal code length about -0.02 bits/res plus the 4-byte flush.
SCOPe delta 0.37: cell 6.12, bond 0.03, header 0.07, jumps 0.04 (2,298 breaks in 7,814 domains), aa 3.99.
The C++ codec reproduces the Python prototype (prototype: 6.72 b/res at rmsd 0.161, delta 0.3, two-fold cross coding
on 5.6k-domain halves; here 6.78 b/res at 0.164 with the smaller DEV-only training set).

Other findings (SCOPe TEST, delta 0.37, measured):
- kappa trades rate for rmsd along the same curve as delta (kappa 0.1/0.2/0.4 at delta 0.3/0.37/0.45 all lie within
  0.03 bit of one curve); kappa 0.2 kept.
- ECVQ statistics from the beam-8 encoder instead of greedy: -0.11 bit at +0.006 A rmsd, i.e. about -0.04 bit at
  equal rmsd: not adopted.
- More context for amino acids: + CA burial (neighbour count in 10 A, 4 classes) 3.93 bits (-0.06 bit,
  -0.007 B/res; needs an O(L^2) integer neighbour count in the decoder; not implemented); + previous amino acid: worse
  (3.98-4.01, over-fitting with 590k DEV residues).
- AFDB entries are cheaper per residue than SCOPe at equal delta (-0.13 bit and lower rmsd) when coded with an AFDB
  model; a SCOPe-DEV model on AFDB costs +0.27 bit, an AFDB model on SCOPe +0.2 bit (at lower rmsd): fit the model on
  the kind of data being stored.

## 4. Encoder and decoder speed

Encoder, SCOPe TEST, delta 0.37, **1 thread** (whole TEST set, 1.32 M residues; `results/encspeed/`):

| beam | coord bits/res | rmsd A | residues/s per thread (two runs, shared machine) |
|---|---|---|---|
| 1 (greedy) | 6.66 | 0.237 | 1.57-1.74 M |
| 2 | 6.48 | 0.212 | 0.97 M |
| 4 | 6.34 | 0.202 | 0.42 M |
| 8 | 6.26 | 0.198 | 0.21-0.27 M |
| 16 | 6.20 | 0.195 | 0.11 M |

32 threads: 3-6 M res/s beam 8, 17-27 M res/s greedy (shared machine, so lower bounds).

Greedy meets the plan's 1 M res/s/thread but costs 0.4 bit/res (0.05 B/res) at equal delta and 40 mA more rmsd;
at equal rmsd the beam saves about 0.6 bit/res. Beam 2 is at the target speed (0.97 M res/s) and keeps about half of
the beam gain. **Default: beam 8** for building databases (54 M x 268 residues = 14.5 G residues at
0.21-0.27 M res/s/thread = 15-19 thread-hours, about 30-40 min on 32 threads; one-time cost; *estimate* from the
measured rate); `--beam 2` when the 1 M res/s/thread target matters more than 0.03 B/res; `--beam 1` for quick builds.

Decoder (AFDB 150k, 39.2 M residues, delta 0.37, includes amino acids):
- CPU: 5.7 M res/s on 1 thread, 188 M res/s on 32 threads (`results/decspeed/`).
- GPU (A40, one thread per entry, entries sorted by length): kernel 265-278 M res/s; 45-60 M res/s including the
  host<->device copies (`afdb_points/*/decode_gpu.json`). SCOPe (11,211 entries, too few threads): 33 M res/s kernel.
- GPU decode + featurize (55-D descriptors + 512-D Stage-1 vectors, the zerop_compact GPU featurizer copied as
  `src/zc_feat_gpu.cu`, decode -> host -> featurizer with its own uploads): **4.5-4.8 M res/s** end to end
  (target 1.5 M); decode is 1 % of it (0.09 s of 8.1-8.8 s for 39 M residues), featurization is the rest.

## 5. Bit-exact decode, CPU and GPU (frozen binaries `bin/zcodec_v1`, `bin/zcodec_gpu_v1`)

`results/bitexact.tsv`: for every operating point the encoder's reconstruction, the CPU decode and the CUDA decode
were compared byte by byte (coordinates, amino acids, names):

| set | points | entries x residues | CPU = encoder | GPU = encoder |
|---|---|---|---|---|
| SCOPe40, all entries | 7 (delta 0.3-0.6, beam 1/8, DEV and AFDB models) | 11,211 x 1,949,312 | 7/7 identical | 7/7 identical |
| AFDB sample | 7 (delta 0.3-0.6, beam 1/8, AFDB and SCOPe models) | 150,000 x 39,233,934 | 7/7 identical | 7/7 identical |

Max abs coordinate difference 0 in all 14 comparisons. The decoder is one shared `__host__ __device__` function with
integer arithmetic only, so this is by construction; the test confirms the build. The encoder refuses inputs whose
decoded coordinates would leave the int32 Q10 range (+-2 M A).

## 6. Accuracy (search on lossy coordinates)

Setting: upstream 0p GPU engine (`upstream/bin/sw_fast_0p_gpu`, k = 1000, 3D rescoring, benchmark flags, aa-weight 1.4)
via `bin/run.py --db`, all 11,211 queries against all targets; each DB rebuilt from the decoded coordinates of *all*
entries (zerop_compact feat-set: descriptors and Stage-1 vectors recomputed; CA for rescoring = decoded), so queries
are lossy too (symmetric, pessimistic). Evaluation: `bin/zeval.py` on the **TEST-fold queries** (7,814 of the 11,202
set), exclusive positives, ROC5; differences with a 10,000-replicate paired bootstrap over whole folds
(`py/acc.py`, `results/accuracy.json`). Stock = the stock engine DB; exact = the original coordinates through the same
rebuild path (identical to stock except tier0 BLAS rounding: ROC5 identical to 4 decimals).

| DB | B/res@268 + index | rmsd A | ROC5 fam / sf / fold | d vs stock fam | d sf [95 % CI] | d fold | wall s |
|---|---|---|---|---|---|---|---|
| stock (2 runs) | (12 B/res CA float32) | 0 | 0.8828 / 0.6181 / 0.1797 | 0 | 0 | 0 | 117.2 / 112.2 |
| exact (rebuild path) | | 0 | 0.8828 / 0.6181 / 0.1796 | +0.0000 | +0.0000 | -0.0000 | 114.9 |
| delta 0.30 beam 8 | 1.853 | 0.164 | 0.8833 / 0.6173 / 0.1789 | +0.0005 | -0.0008 [-0.0031, +0.0015] | -0.0008 | 114.1 |
| **delta 0.37 beam 8** | **1.788** | 0.197 | 0.8824 / 0.6164 / 0.1790 | -0.0004 | **-0.0017** [-0.0040, +0.0004] | -0.0007 | 113.3 |
| delta 0.41 beam 8 | 1.757 | 0.217 | 0.8816 / 0.6137 / 0.1771 | -0.0012 | -0.0044 [-0.0070, -0.0020] | -0.0026 | 111.7 |
| delta 0.45 beam 8 | 1.731 | 0.236 | 0.8811 / 0.6140 / 0.1765 | -0.0017 | -0.0041 [-0.0066, -0.0017] | -0.0031 | 110.7 |
| delta 0.60 beam 8 | 1.652 | 0.309 | 0.8793 / 0.6123 / 0.1740 | -0.0035 | -0.0058 [-0.0087, -0.0030] | -0.0057 | 110.7 |
| delta 0.37 greedy | 1.839 | 0.237 | 0.8815 / 0.6122 / 0.1755 | -0.0013 | -0.0058 [-0.0087, -0.0033] | -0.0042 | 111.9 |
| delta 0.37 beam 8, AFDB-fitted model (all SCOPe out of sample) | 1.815 | 0.187 | 0.8821 / 0.6158 / 0.1805 | -0.0007 | -0.0023 [-0.0044, -0.0003] | +0.0008 | 111.6 |
| **delta 0.45 beam 8, exact Stage-1 index** | **1.731** | 0.236 | 0.8821 / 0.6154 / 0.1778 | -0.0007 | **-0.0027** [-0.0042, -0.0012] | -0.0019 | 114.3 |
| delta 0.60 beam 8, exact Stage-1 index | 1.652 | 0.309 | 0.8819 / 0.6154 / 0.1765 | -0.0009 | -0.0027 [-0.0042, -0.0013] | -0.0031 | 114.2 |
| stock, aa-weight 0 | | 0 | 0.8767 / 0.6117 / 0.1789 | -0.0061 | -0.0064 [-0.0088, -0.0042] | -0.0008 | 111.4 |
| delta 0.37 beam 8, aa-weight 0 | 0.812 + 0.478 | 0.197 | 0.8766 / 0.6091 / 0.1781 | -0.0062 | -0.0090 [-0.0119, -0.0063] | -0.0016 | 113.8 |

Readings:
- delta 0.30 is indistinguishable from stock; **delta 0.37 is within 0.003 on all three levels** (point estimates;
  the superfamily CI reaches -0.004, so "within 0.003" is not proven at 95 %); delta >= 0.41 loses about 0.004 sf
  (CI excludes 0).
- Most of the loss at coarse delta comes from the **Stage-1 vectors**: with the index computed from the exact
  coordinates (it is stored anyway, <= 128 B/entry) and only descriptors + rescoring CA from decoded coordinates,
  delta 0.45 and even 0.6 lose only -0.0027 sf. Stage-1 vectors from decoded coordinates have cosine 0.976-0.984 to
  the exact ones and keep only 72-77 % of the exact top-10 Stage-1 neighbours (`results/stage1_fidelity.json`;
  AFDB 10k: 0.983-0.989, 76-80 %). **Recommendation: build the index from the original coordinates**; then
  delta 0.45 (1.735 B/res AFDB) passes with margin, and the coordinate payload can go to delta 0.6 at -0.003.
- Beam search matters for accuracy, not only rate: greedy at delta 0.37 has the rmsd of beam-8 delta 0.45
  (0.236 vs 0.235 A, all entries; bond-vector error even lower, 0.263 vs 0.280 A) but loses more (-0.0058 vs -0.0041
  sf). So rmsd/bond error are not sufficient proxies for search accuracy; the cause was not analysed.
- An AFDB-fitted model applied to SCOPe (no SCOPe data in the model at all) is as accurate (-0.0023 sf) at +0.2 bit.
- Amino acids: dropping them costs -0.0061 / -0.0064 fam / sf on stock coordinates and -0.0062 / -0.0090 on lossy
  ones (lossy vs lossy-free at aa-weight 0: -0.0025 sf), far above the 0.003 budget, while the saving (0.50 B/res)
  is not needed to meet 1.8 B/res. **Keep amino acids.**
- Search wall time on the rebuilt DBs: 110.7-114.9 s vs stock 112.2-117.2 s (two runs): unchanged, as expected (the
  engine reads a regular DB; decode/featurize cost is discussed in section 8).
- AFDB has no labels: AFDB accuracy is not measured; the AFDB proxies are rmsd (lower than SCOPe at equal delta) and
  Stage-1 fidelity (higher than SCOPe at equal delta).

## 7. Amino acids and 3Di: the numbers that decide

Amino acids: 3.99 bits/res (0.499 B/res) with the geometry context, 4.17 order-0, 3.93 with burial (not
implemented). Dropping them: -0.0061 / -0.0064 / -0.0008 ROC5 fam / sf / fold on TEST (section 6), 12x the
saving's worth in the accuracy budget; the 1.8 B/res gate is met with them. **Decision: keep amino acids (lossless).**
Spending 0.5 B/res on finer coordinates instead buys nothing: delta 0.30 is already at stock accuracy.

3Di (`py/tdi.py`, `results/tdi.json`; Foldseek d609cff 3Di of the stock SCOPe Foldseek DB = full backbone):
- stored on its own: 3.94 bits/res order-0, 3.39 order-1 (0.42 B/res), 3.87 given the amino acid;
- derived from C-alpha only (Foldseek createdb on CA-only PDB files): agrees with the full-backbone 3Di at 88.6 % of
  residues from exact CA and 79.2 % from delta-0.37 decoded CA (TEST domains);
- stored as a residual given the 3Di derived from the decoded CA: 1.21 bits/res (0.15 B/res; 0.77 bits from exact CA).
- 0p itself does not read 3Di. Decision: **3Di is not stored** in the compact store. If a later stage needs the true
  3Di (e.g. a 3Di-based Stage-1 index), the cheapest exact option is the residual (0.15 B/res); if an approximate 3Di
  is enough, derive it from the decoded CA (0 B/res, 79 % agreement).

## 8. Search time (from the compact store)

- Stock GPU 0p, all 11,211 queries, k = 1000: 110.3 s (lead's records, 3 repeats) and 112.2-117.2 s in this batch,
  i.e. about 10 ms per query (stage 2 28 s, stage 3 75 s). DBs rebuilt from decoded coordinates: 110.7-114.9 s (same).
- Decode + featurize of the shortlist on demand per query: 1000 x 174 res (SCOPe) = 174 k residues at 4.5-4.8 M res/s
  = 36-39 ms per query, **about 4x the search time itself** (*estimate* from the measured throughput). Decoding alone
  is 0.6-0.7 ms per query (265 M res/s kernel). So the 15 % search-time gate holds only if descriptors are not
  recomputed per query: decode+featurize the database once per batch (SCOPe: 1.95 M residues = 0.42 s = 0.4 % of a
  110 s batch) or cache decoded candidates. At AFDB scale (14.5 G residues) a full decode+featurize is 50-54 min of
  GPU time (*estimate*), so per-query shortlist decoding needs a featurizer about 25x faster than today's
  4.5 M res/s, or batching of queries so that shortlists overlap. This is the open problem of phase 5's
  "search straight from the store"; the codec's own decode cost is not the bottleneck.

## 9. Files

- `src/zgeom.h` (integer geometry, rANS decode, shared decoder), `src/zcodec.cpp` (encoder, store, CPU decoder,
  tools), `src/zcodec_gpu.cu` (CUDA decoder, decode+featurize), `src/zc_feat_gpu.cu` (copy of the zerop_compact GPU
  featurizer), `build.sh`.
- `py/zmodel.py` (model files + training), `py/collect.py` (rate table), `py/acc.py` (accuracy with paired
  bootstrap), `py/tdi.py` (3Di), `py/aa_entropy*.py`, `py/paper_rows.py`.
- `models/v1_d*_{dev,afdb}.zcm` (+ `.train.json`): DEV-fitted (SCOPe) and AFDB-30k-fitted models.
- `points/<tag>/`: SCOPe stores (`store.*`, all 11,211 entries), `decoded.coords.bin` (**decoded coordinates in
  set.names.txt order, canonical frame, exact amino acids**: use with `--seg data/prep/set.seg.bin`), TEST and ALL
  reports, CPU/GPU comparisons. `afdb_points/<tag>/`: AFDB reports, index/name files, comparisons.
- `jobs/`: `mkpoint.sh` (encode + DB rebuild), `afdb_point.sh`, `search_points*.sh` (queue jobs), GPU direct tests.
- `search/`: run records of the searches; `results/`: rates.csv, bitexact.tsv, tdi.json, accuracy.json, speeds.
- `paper_rows.csv` (333 rows; regenerate with `py/collect.py && py/paper_rows.py`).
- DBs rebuilt from decoded coordinates live on the RAM disk (`/dev/shm/zerop_master/h_codec/db/<tag>/db`,
  `<tag>_x1` = exact Stage-1 index); `jobs/mkpoint.sh TAG MODEL BEAM` / `jobs/mkmixed.sh TAG` rebuild them in seconds.
  Note: in `points/*/store.*` and `decoded.coords.bin` the DEV entries are coded with a model fitted on them
  (in-sample); every reported rate/rmsd is TEST-only (`test_report.json`).

## 10. What remains / caveats

1. Search time from the store (section 8): per-query decode + featurize of a 1000-candidate shortlist costs ~4x the
   search; needs a much faster featurizer, batching, or caching (lead's phase-5 "search straight from the store").
2. "Within 0.003" at delta 0.37 holds for point estimates; the superfamily CI lower bound is -0.004. The safer design
   is delta 0.45 with the Stage-1 index computed from the original coordinates (-0.0027 sf, CI [-0.0042, -0.0012]).
   Not yet checked on CATH or with full-precision queries against lossy targets (should be no worse).
3. Encoder: 1 M res/s/thread is met by greedy (1.6-1.7 M) and beam 2 (0.97 M), not by the default beam 8
   (0.21-0.27 M); beam 8 is kept because it is better in rate and accuracy and encoding is one-time.
4. Not implemented: burial context for amino acids (-0.06 bit/res), a smaller model file (12.7 MB raw, 2.0 MB zstd;
   per database, so it matters only for small databases), an index-side rate trade.
5. Queued, not finished at the time of writing: `hc_afdb_train100k` on `zerop_cpu` (AFDB models fitted on 100k
   entries; results will appear as `afdb_points/a*_b8_t100k/` and `models/v1_d*_afdb100k.zcm`).
6. All AFDB numbers are on a 150k subset of the 7.5 M AFDB50 sample; no AFDB accuracy (no labels).

## 10. Search from the store: design (lead, 18:35; measurements queued as p5_feat_breakdown, p5_expand_speed)

What each engine stage needs from a target, and what the store must deliver:

| stage | needs | from the compact store |
|---|---|---|
| 1 shortlist | t0 (512-D fp16, or a 128 B code) + z3 (256 B) + r_t (4 B) | stored as-is in the index (part of the 1.8 B/res budget only via the 128 B index; the full fp16 vectors are a separate, optional fast tier) |
| 2 int8 SW | 55-D descriptors per residue of every shortlisted target (K = 500-2000) | decode (265 M res/s) + descriptor kernels (k_prep + k_feat) |
| 3 rescoring | coordinates of gated pairs only (about 25 % of the shortlist at T = 35) | decode only |

The measured 4.5-4.8 M res/s "decode + featurize" path computes, per entry, also the pooled 512-D vector (k_pool + three
FP32 SGEMMs in pedantic mode), uploads decoded coordinates from host memory again, and allocates/frees all buffers
per batch. For search, the 512-D vector is not needed (it is in the index). Plan, in order of expected gain:
1. **Descriptor-only path, device-resident.** decode -> k_to_float -> k_prep -> k_feat directly on the GPU (no host
   round trip, persistent buffers, no pool/SGEMM). Expected cost per query = K x L / (descriptor throughput);
   the breakdown job says which share of the 8.1-8.8 s for 39 M residues is descriptors.
2. **Per-batch union.** Queries are processed in batches; featurize each distinct shortlisted target once per batch.
   All-vs-all SCOPe: the union is the database (1.95 M residues, 0.42 s per 11 k queries = 0.04 ms/query).
   For a few queries against 54 M entries there is no overlap and cost is K x L per query.
3. **Hub cache.** CSLS-corrected Stage 1 lowers but does not remove hubness; entries that appear in many shortlists
   can be kept featurized (int8 descriptors, 55 B/res, outside the 1.8 B/res store). Size of the useful cache to be
   measured from the phase-1c shortlist dumps (SCOPe queries against 7.5 M AFDB).
4. **Smaller K where it is free.** fast mode K = 500 halves the per-query featurization.
Gate reading: the 15 % search-time gate is evaluated for the default configuration (precomputed DB in RAM) and
separately for "straight from the store", where it is reported as an extra per-query cost, not hidden.

### 10.1 Where the decode + featurize time goes (measured 2026-12-15, SCOPe40 store d0.37_b8, 1.95 M residues, A40)
Best of 3 (`ZC_GPU_TIMING`): decode kernel 0.058 s (34 M res/s); featurize path 0.41-0.45 s =
upload 0.03 + **descriptors (k_prep + k_feat) 0.061 s** + **pooling 0.230 s** + SGEMM 0.015-0.020 + download/free
0.07-0.12 s. The descriptors that Stage 2 needs are 15 % of the path (32 M res/s); pooling for the 512-D vector
(not needed in search: it is in the index) is 55 %, transfers and allocations 25 %. Estimate for a device-resident
descriptor-only path: decode + descriptors ≈ 1 / (1/34 + 1/32) ≈ 16 M res/s, i.e. K = 1000 SCOPe-sized targets
(174 k residues) ≈ 11 ms per query when queries are batched so that the GPU is full (one decoder thread per entry:
a single 1000-entry shortlist fills under 1 % of the GPU). Measured per-shortlist numbers: p5_shortlist_desc (queued).

## 11. Shortlist decode + Stage-2 descriptors straight from the compact store (measured 2026-12-15 20:50, A40 GPU 6 alone)

`zcodec decode ... --gpu --shortlist K --nq 200` (`research/master/phase5/src`, binary `phase5/bin/zcodec_gpu_sl`): for each
of 200 queries, K random entries are decoded on the device and their Stage-2 descriptors computed (descriptor-only
path). Bitwise check against the full decode path on SCOPe: 0 entries differ. K1000 (other K in `phase5/shortlist_*.json`):

| Store | residues / query | decode ms | descriptors ms | total ms / query |
|---|---|---|---|---|
| SCOPe40 | 173,581 | 13.6 | 5.7 | 19.3 |
| AFDB 150k | 262,390 | 10.6 | 12.3 | 23.0 |

Verdict: per-query decoding of a 1000-entry shortlist costs ~20 ms, 5x the whole 4 ms budget (the section-10 estimate was
~11 ms). A first measurement (41-45 ms) was taken while GPU 6 was shared and is superseded (`phase5/shared_gpu6/`). The compact
store therefore stays a storage / transfer format (1.79 B/res, one-time expansion, section 12), and search runs on the
expanded store; batching many queries' shortlists into one decode is the remaining route to on-the-fly decoding (not built).

## 12. One-time expansion of the compact store into the search DB (measured 2026-12-15 20:45, 200,000 random AFDB entries, 52.3 M residues)

| Mode | decode | featurise | write | wall | peak RAM |
|---|---|---|---|---|---|
| GPU (A40 GPU 6) + 16 threads | 2.6 s | 41.7 s | 21.3 s | 68 s | 32 GB |
| CPU, 16 threads | 1.5 s | 52.2 s | 24.2 s | 80 s | 21 GB |

Shared machine (load around 45 of 192 cores while measured; the CPU run used the project's 16-thread budget, not 32 as first
planned). Extrapolated linearly to 54 M entries (270x): about 5 h on the GPU path, 6 h on 16 CPU threads, plus ~1.1 TB written (14.1 G residues)
for the expanded DB at 78 B/residue. The featurise step (tier-0 pooling included) dominates; it is a one-time cost.

## 13. Search from the store in batch mode, end to end (measured 2026-12-15 21:59, A40 GPU 6 alone; `jobs/p5_store_batch.sh`)

Whole SCOPe40 store (11,211 entries, 1.95 M residues, 1.79 B/res) expanded on the GPU path, then the tool's default
search (K = 1000, all 11,211 queries) on the freshly expanded DB:

| Step | time |
|---|---|
| expand store -> search DB (3 repeats, wall incl. process start) | 2.83 / 2.94 / 3.26 s (decode 0.03 s, featurise 1.35 s, write 0.87 s) |
| search, default mode | 47.4 s engine-internal = 4.23 ms/query |
| total, decode once per batch | ~50.3 s = 4.49 ms/query (+6-7 %) |

ROC5 on the freshly decoded DB: all 0.918 / 0.681 / 0.247, TEST 0.915 / 0.674 / 0.223, the same as the tool's default
run. So per query batch (here: all queries at once), searching straight from the 1.79 B/res store costs +6-7 % time,
inside the 15 % gate. This holds when a batch is large enough to amortise decoding the whole store; for single queries
against a large store the per-shortlist path (section 11, ~20 ms/query) or the one-time expansion (section 12) applies.

## 14. Batched shortlist decoding (measured 2026-12-15 22:23, A40 GPU 6 alone; `jobs/p5_shortlist_group.sh`)

The shortlists of G queries are decoded and featurised in one launch (`ZC_SL_GROUP=G`, `src/zcodec_gpu.cu`, binary
`phase5/bin/zcodec_gpu_slg`); K = 1000 random entries per query, 50 timed groups, times per query:

| Store | G | decode ms | descriptors ms | total ms / query |
|---|---|---|---|---|
| AFDB 150k (262 k residues / query) | 1 | 11.08 | 12.40 | 23.48 |
| | 8 | 2.01 | 11.73 | 13.74 |
| | 32 | 0.85 | 11.59 | 12.43 |
| | 128 | 0.59 | 11.68 | 12.27 |
| SCOPe40 (174 k residues / query) | 1 | 13.25 | 5.75 | 19.01 |
| | 4 | 6.15 | 5.42 | 11.56 |
| | 11 (whole store) | 3.54 | 5.29 | 8.83 |

Batching removes the decode cost (one thread per entry no longer starves the GPU: 11.1 → 0.6 ms on AFDB), halving the
total. What remains is the Stage-2 descriptor kernel at ~22 M residues/s on AFDB-length entries (32 M res/s on SCOPe),
which is already saturated, so 12 ms/query for 1000 AFDB-sized candidates is the floor of this path: 3x the 4 ms budget.
Per-query search from the store therefore needs a faster descriptor kernel (or descriptors stored, +~55 B/res); the
batch mode of section 13 (decode the whole store once per batch) and the one-time expansion remain the recommended modes.
