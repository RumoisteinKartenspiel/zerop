# baselines: reference numbers on the zerop-frontier test bed

SCOPe40: N = 11,211 entries, R = 1,949,312 residues, mean L = 173.9. Queries: the fixed 2,000 subset
(`data/prep/queries_sub.txt`) against all 11,211 targets, self hits excluded, evaluated with
`harness.evaluate_hits` / `evaluate_tsv` (queries="sub"). Everything below was measured unless marked *estimate*.

## 1. Comparison table

All searches use 4 threads, CPU only. Wall times were measured on a heavily loaded shared machine (load 20 to 150
on 32 cores) at nice 19, so the **ratio to stock 0p run back to back** is the number that matters, not the absolute.
ms/query = search wall / 2000.

| method | per-res B | per-entry B | total B/res @L=174 | ROC5 fam/sf/fold | sens@FDR 1/5/10% | wall s (ms/q) | vs stock 0p r3d1 (neighbouring runs) |
|---|---|---|---|---|---|---|---|
| stock 0p, --rescore3d (0PDBv4 DB) | 72.0 (55 feat + 4 rscale + 12 CA + 1 aa) | 1087 (1024 tier0 + 63 meta) | 78.25 | 0.899/0.640/0.215 | 0.151/0.412/0.476 | 113 to 173 (57 to 86) | 1 |
| stock 0p, no rescoring | same | same | 78.25 | 0.881/0.596/0.180 | 0.086/0.263/0.336 | 32 to 53 (16 to 27) | about 0.3 |
| stock 0p with upstream .ca_d16 (CA 6.07 B/res) | 66.0 | 1099 | 72.3 | **identical hits file** (cmp) to stock | same | 109 | about 1 |
| Foldseek 3Di+AA default (`-e 10 --max-seqs 1000`) | 2.0 (aa+3Di) / 8.0 with `_ca` | about 89 without CA (incl. `\n\0`, indexes, headers, lookup, source), about 117 with CA | 2.51 (no CA) / **8.67** (full DB) | 0.876/0.597/0.154 (bits) | 0.125/0.384/0.439 | 78.3 search + 15.9 convertalis (39 ms) | 0.45 to 0.48 (stock 173 s before, 164 s after) |
| Foldseek exhaustive (`--exhaustive-search 1`) | same DB | same | 8.67 | **0.910/0.630/0.171** (bits) | 0.125/0.387/0.447 | 265.5 + 51.7 (133 ms) | 1.6 to 1.9 (stock 164 s before, 143 s after) |
| Foldseek TM-align mode (`--alignment-type 1`) | same DB | same | 8.67 | 0.816/0.513/0.132 (alntmscore); 0.843/0.573/0.143 (qtmscore); 0.855/0.593/0.155 (bits column) | 0.029/0.196/0.296 (alntm) | 2942 + 78 (1471 ms) | about 21 to 26 (stock 143 s before, 113 s after) |
| our compact store (zerop_compact, lossless CA + aa + names + SQ8 Stage-1) | 4.95 (frames: CA+aa+names+breaks, not separable from the build report) | 512 SQ8 + 2 offsets | 7.95 | identical to stock by design (`--exact`), search not rerun here | | build 15 s | |
| upstream plan (d16 CA + aa + fp16 Stage-1 + meta, descriptors recomputed) *estimate* | 7.0 | about 1100 | 13.3 (L=174), 11.1 (L=268) | identical to stock if recompute is bit-exact (not measured) | | not measured (adds featurization of every Stage-2 candidate) | |

Foldseek ranking notes: bits and prob give the same ROC5 (prob saturates at 1.0, so its sens@1%FDR is 0);
E-value ranking is worse (default 0.863/0.557/0.125). TM mode is best ranked by its own `bits` column, not by
TM-score; alntmscore is the worst. Mean hits returned per query: default 315, exhaustive 688, TM 412.
Foldseek `search` wall includes building the k-mer prefilter index on the fly (no `createindex`), and `-a 1`
(backtrace, as `easy-search` does) so TM columns can be printed.

**Key point**: Foldseek exhaustive 3Di+AA beats stock 0p+rescore3d at family level (0.910 vs 0.899) but loses at
superfamily (0.630 vs 0.640) and clearly at fold (0.171 vs 0.215) and sens@FDR, at 8.67 B/res for its full DB
(2.5 B/res without coordinates). Default Foldseek is about 2x faster than stock 0p+rescore3d and roughly equal to
stock 0p *without* rescoring in accuracy (0.876/0.597/0.154 vs 0.881/0.596/0.180), i.e. weaker at fold level.

## 2. Foldseek DB size by file and entropy

Foldseek binary (read-only): `$FOLDSEEK_BIN`,
`foldseek version` = `463739e0014a1549a527de589102cde98f802f37`. `createdb ../../data/scop/pdbx fs/db/scope40 --threads 4 --gpu 0`.

| file | content | B/res | B/entry |
|---|---|---|---|
| scope40 | amino acids + `\n\0` | 1.012 | 175.9 (= L + 2) |
| scope40_ss | 3Di + `\n\0` | 1.012 | 175.9 |
| scope40_ca | C-alpha, int16 deltas (about 6 B/res + about 10 B/entry) | 6.060 | 1053.7 |
| scope40_h | headers (names) | 0.052 | 9.0 |
| .index files (aa, ss, ca, h) | text "key off len" | 0.093 + 0.093 + 0.100 + 0.074 | 16.2 + 16.2 + 17.5 + 12.9 |
| .lookup, .source | id/name/file maps | 0.104 + 0.075 | 18.0 + 13.0 |
| **total** | | **8.674** | |
| total without `_ca*` (3Di+AA only) | | **2.514** | |

Adaptive (sequential add-1/2 / KT) code length over the whole DB, bits per residue (`scripts/fs_sizes_entropy.py`,
`scripts/joint_entropy.py`):

| stream | order 0 | order 1 | order 2 | xz -9e |
|---|---|---|---|---|
| 3Di | 3.913 | 3.355 | 3.103 | 3.362 |
| AA | 4.193 | 4.187 | 4.205 (context dilution) | 4.360 |
| 3Di given AA_i | 3.838 | | 3.122 (given AA_i, 3Di_{i-1}, 3Di_{i-2}) | |
| AA given 3Di_i | 4.117 | 4.114 (+AA_{i-1}) | | |
| (AA,3Di) pair | 8.030 | 7.486 | | |

Best factorization: 3Di order 2 (3.09) + AA given 3Di_i (4.12) = **7.21 bits = 0.90 B/res** for a lossless
entropy-coded 3Di+AA store (per-residue part only; plus names/offsets per entry). Amino acids alone cost about
4.1 to 4.2 bits/res whatever the context, so any "1 byte per residue" store that keeps the sequence has
only about 3.8 bits/res left for structure, which is about the cost of a coded 3Di string. Model cost is
included in these adaptive numbers; at 54M entries the order-2 numbers would drop slightly.

## 3. Upstream 0p compression (compressca) and the stock DB

`cp data/prep/db/scope40.* d16/; sw_fast_0p_mmap compressca d16/scope40 --verify` ->
`n_jumps=17 in_bytes=23391744 out_bytes=11830880 ratio=1.977 max_coord_err=0 bit_mismatches=0`.
With the float `.ca` deleted from the copy, `harness.search(d16/scope40, rescore3d=True, threads=4)` produced a hits
file **byte-identical** (`cmp`) to stock (stock itself is deterministic: two stock runs were byte-identical).

What `.ca_d16` stores (zerop/cpp/zerop_ca_d16.h, run_compressca): 64 B header (magic `0PCAD16`, n_doms, total_res,
scale = 1000, n_jumps, CRC32 of the .meta DomRec table); one float32 xyz anchor per entry (12 B/entry); int16
deltas on the 0.001 A grid for every residue in per-domain SoA (6 B/res, residue 0 = 0); then 24-byte jump records
(u64 global residue index + float xyz + pad), sorted, binary-searched at decode. A residue becomes a jump (sentinel
-32768 in all three deltas) when any delta exceeds +-32.767 A or the float is not exactly reproducible from the
0.001 A grid. Here 17 jumps (408 B). Limits: lossless only for 3-decimal input; random access needs a sequential
decode from residue 0 of the entry; no entropy coding (a 3.8 A virtual bond costs 48 bits where about 20 to 25 would do);
L is uint16 in DomRec (<= 65,535); `.ca_d16` is preferred automatically if present.

Stock 0PDBv4 DB per file:

| file | B/res | B/entry |
|---|---|---|
| .feat_u8 (55-D int8 descriptors) | 55.000 | 9563 |
| .rscale_f32 (per-residue dequant scale) | 4.000 | 696 |
| .ca (float32 SoA) | 12.000 | 2087 |
| .aa | 1.000 | 174 |
| .tier0_fp16 (512-D Stage-1) | 5.889 | 1024 |
| .meta (64 B header + 32 B DomRec + hash 8 B x 2^ceil(log2 2N) = 23.4 B/entry here + names 8 B/entry) | 0.365 | 63.4 |
| total | 78.25 | |
| .ca_d16 (replaces .ca) | 6.069 | 1055 (6 B/res + 12 B/entry + jumps) |

Upstream plan (*estimate from measured file formats*): per residue 6 (d16 deltas) + 1 (aa) = **7 B/res**; per
entry 12 (anchor) + 1024 (fp16 512-D) + 32 (DomRec) + 16 to 32 (hash, take 24) + name (8 B SCOPe, about 16 B AFDB)
= **about 1100 B/entry**. Total 7 + 1100/174 = **13.3 B/res on SCOPe40**, 7 + 1108/268 = **11.1 B/res at AFDB
lengths**; at 54M entries about 161 GB (87 GB CA, 14.5 GB aa, 55 GB Stage-1). The per-entry Stage-1 vector is
more than a third of the total at AFDB lengths, and the fp32 brute-force Stage-1 scan over 54M x 512 is the
part that does not scale without an index. rscale_f32 disappears if descriptors are recomputed.

## 4. Our earlier compact store (zerop_compact)

`venv/bin/python zerop/scripts/export_compact_tables.py compact/tables; ZC_NULL_TABLE=compact/tables/null_moments.f64
OMP_NUM_THREADS=4 zerop/bin/zerop_compact build data/prep/set.coords.bin compact/tables/tier0_proj.f32 compact/scope40 --seg data/prep/set.seg.bin`
(15 s): frames (rANS CA vs 3.8 A bond + aa + names + breaks, zstd with 32 KB dictionary) **4.955 B/res**
(pre-zstd 5.017), offsets 0.012, dict+models 0.036, SQ8 Stage-1 2.945 (512 B/entry), sq8x 0 -> **7.95 B/res**
on SCOPe40 (vs 6.9 on AFDB50 because SCOPe entries are shorter and the 512 B/entry weighs more). The build report
does not split CA from aa/names inside the frames.

## 5. Published compact structure-search / compression methods (from memory, not measured here)

Numbers marked (?) are uncertain; none were re-measured on our subset.

| method | what is stored | size | accuracy on SCOPe40 |
|---|---|---|---|
| Foldseek 3Di+AA (van Kempen 2023) | 3Di + aa strings (+ CA for TM/lDDT) | 2 B/res raw, about 0.9 B/res entropy (measured above), 8.7 B/res full DB | measured above |
| 3Di-only search (Foldseek/MMseqs2 on 3Di) | 3Di string | 1 B/res raw, about 3.1 bits/res coded | lower than 3Di+AA; exact numbers (?) |
| ProstT5 (Heinzinger 2024) | aa only; 3Di predicted by a 3B-parameter pLM at query/DB build time | about 4.2 bits/res (sequence) | reported close to Foldseek with real 3Di (?) |
| Foldcomp (Kim 2023) | backbone torsions + side-chain angles, anchors, lossy (about 0.1 A) | about 13 B/res full atom (?) | compression only, no search |
| ESM3 VQ-VAE structure tokens (Hayes 2024) | one token of a 4096 codebook per residue | 12 bits/res = 1.5 B/res; reconstruction about 1 A RMSD (?) | not a search method; token search accuracy unknown |
| other tokenizers (FoldToken, DPLM-2, ProTokens, Bio2Token) | discrete codes per residue | about 10 to 13 bits/res (?) | not reported for SCOPe40 search (?) |
| TM-Vec (Hamamsy 2023) | 512-D vector per protein from sequence | 2 KB/entry fp32 (?) | weaker than structure aligners on remote homology (?) |
| PLMSearch (Liu 2024) | ESM-1b mean embedding per protein (1280-D) | about 2.5 to 5 KB/entry (?) | reported near Foldseek on SCOPe40 (?) |
| Progres (Greener 2024) | 128-D GNN embedding per domain | 256 to 512 B/entry (?) | reported around Foldseek level at fold (?) |
| Reseek (Edgar 2024) | "mu" alphabet + several per-residue structure features | a few B/res (?) | reported more sensitive than Foldseek on SCOP40 (?) |
| Dali / TM-align | full coordinates | 12 B/res (float CA) or PDB text | Dali best at fold level classically; very slow (?) |

## Skipped / caveats
- No `all`-query runs; subset only.
- Search accuracy of the compact store and of the upstream plan with recomputed descriptors not measured (both are
  designed to be identical to stock; .ca_d16 alone is verified identical).
- The compact store's frame bytes not split into CA vs aa vs names.
- Absolute timings are noisy (shared machine at load up to 150); use the back-to-back ratios.
- Literature table is from memory; every (?) number needs checking.

## Files
- `fs/run_all.sh` (timing driver: stock 0p + three Foldseek modes), `fs/timing.txt`, `fs/res_{default,exhaustive,tm}.m8`,
  `fs/eval_*.txt`, `fs/sizes_entropy.json`, `fs/joint_entropy.json`, `fs/cmds.sh` (createdb)
- `scripts/eval_foldseek.py`, `scripts/fs_sizes_entropy.py`, `scripts/joint_entropy.py`, `scripts/d16_identity.sh`,
  `scripts/compact_build.sh`, `scripts/sizes_table.py` -> `sizes.txt`
- `d16/scope40.ca_d16`, `compact/`, `zp/stock_r3d{1,0}_a.tsv`
- Note: `fs/timing_attempt1_noaln.txt` is a first attempt without `-a` (convertalis failed); default search took 77.4 s there.
