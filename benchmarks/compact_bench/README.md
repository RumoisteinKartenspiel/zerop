# Compact store benchmark: SCOPe40 all-vs-all, five modes

This compares zerop's full 0PDBv4 database (CPU and CUDA engines), the compact store (CPU and
CUDA), and Foldseek on database size, search speed and retrieval accuracy.

**Setup**
- **Data:** SCOPe40 v2.01, Foldseek's benchmark set (`scop40pdb.tar.gz`, labels `scop_lookup.fix.tsv`).
  All 11,211 domains (1,949,312 residues) passed the backbone filter in `prepare_scope40.py`.
  The paper uses 11,202, and its held-out query split is only in the unpublished Zenodo deposit, so
  every domain is searched against all others with self hits excluded.
- **Hardware:** AMD Threadripper PRO 5955WX on 16 threads, NVIDIA RTX 6000 Ada (driver 535,
  CUDA 12.3). Compact candidate DBs are written to `/dev/shm`. One timed run per mode, warm page cache.

**zerop settings (all four zerop modes)**
- top-k 1000 and `--max-out 1000`;
- scoring: `--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --aa-weight 1.4 --comp-bias --rev`;
- `--rescore3d`, the paper's primary configuration;
- query features from the Python reference (`zerop.search.featurize_files`).
- The compact modes use `zerop_compact stage1 --exact --n 1000`, then `expand`, then the stock engine
  of the same family (`sw_fast_0p_mmap` for C, `sw_fast_0p_gpu` for D).

**Foldseek settings:** `foldseek search -e 10 --max-seqs 1000` (3Di+AA, default prefilter), commit b853a93.
Hits are ranked by bit score.

**Metrics**
- **ROC1/ROC5** as in the paper and the Foldseek benchmark. Family TP = same family; Superfamily TP =
  same superfamily but different family; Fold TP = same fold but different superfamily; FP = different
  fold; other hits ignored. ROC5 = mean fraction of TPs ranked before the 1st…5th FP. 95% CIs come from
  a 1,000-sample percentile bootstrap over queries.
- **Sensitivity at FDR 1/5/10%:** all hits pooled over all queries; TP = same superfamily, FP =
  different fold; measured at the lowest score threshold whose FDR is at most α.

## Results

These results (and `results_scope40.json`) were produced before `zerop_compact` stored segment
breaks and `.sq8x` float vectors and placed the `--exact` cut at rank n+1. They have not been
re-run.

| Mode | DB size (B/res) | Search, 11,211 queries | ms/query | ROC5 Family | ROC5 Superfamily | ROC5 Fold | Sens. @ FDR 1 / 5 / 10% |
|---|---|---|---|---|---|---|---|
| A zerop 0PDBv4, CPU | 78.25 | 138.4 s | 12.3 | 0.887 [0.882, 0.892] | 0.622 [0.615, 0.629] | 0.204 [0.198, 0.210] | 0.221 / 0.394 / 0.452 |
| B zerop 0PDBv4, CUDA | 78.25 | 51.1 s | 4.6 | 0.887 | 0.622 | 0.204 | 0.221 / 0.394 / 0.452 |
| C compact, CPU | **7.94** | 141.6 s | 12.6 | 0.887 | 0.622 | 0.204 | 0.221 / 0.394 / 0.452 |
| D compact, CUDA | **7.94** | 56.0 s | 5.0 | 0.887 | 0.622 | 0.204 | 0.221 / 0.394 / 0.452 |
| E Foldseek 3Di+AA | 8.67 | 138.0 s | 12.3 | 0.860 [0.854, 0.865] | 0.580 [0.573, 0.587] | 0.146 [0.140, 0.151] | 0.190 / 0.382 / 0.431 |

C and D were timed in a separate run right after A, B and E, on the same store and machine, after
the 8-bit scan was sped up (commit 338a0ec). The first version of the scan (commit f571d6a, no longer
in the code) took 172.6 s (15.4 ms/query) on the CPU and 76.8 s (6.9 ms/query) on CUDA, with the same
accuracy and the same agreement numbers.

ROC1 (Family / Superfamily / Fold): 0.872 / 0.584 / 0.147 for A–D and 0.843 / 0.538 / 0.103 for
Foldseek. Queries per level: 8,975 / 8,636 / 5,488. Every metric of B–D equals A to three decimals.

**Agreement with mode A** (11,211,000 hits):

| Mode | Hits with identical score | Hits replaced at the Stage-1 boundary | Largest score difference |
|---|---|---|---|
| B zerop CUDA | 10,885,882 (97.1%) | 51 | 11.5 |
| C compact CPU | **all 11,210,847 shared hits** | 153 (0.0014%) | 0 |
| D compact CUDA | 10,885,752 (97.1%) | 185 | 11.5 |

Notes on the agreement table:
- **Compact CPU (C):** every hit it shares with A has a bit-identical score. The 153 replaced hits
  come from the 512D Stage-1 vectors: the C++ port matches `pool.py` to about 4e-6, which
  occasionally flips an fp16 value. That decides which candidates the engine's own top-1000 cosine
  cut keeps. The compact shortlist itself contains the float top-1000 (`--exact`).
- **CUDA modes (B, D):** the score differences come from zerop's own CUDA engine and appear the same
  way on the full 0PDBv4 database. The compact CUDA path adds nothing to them, because its
  descriptors match the CPU's except for rare last-bit `exp` rounding.

**Where the time goes in the compact modes**

| Step | C (CPU) | D (CUDA) | First version, CPU | First version, CUDA |
|---|---|---|---|---|
| 8-bit scan and shortlist | 2.8 s | 1.8 s | 28.6 s | 11.8 s |
| Decode and recompute descriptors for the shortlist union (all 11,211 domains), write the candidate DB | 2.7 s | 2.1 s | 4.4 s | 4.6 s |
| Stock zerop search on the candidate DB | 136.2 s | 52.1 s | 139.7 s | 60.4 s |

Mean shortlist: 1,633 candidates per query.

**Build times:** compact store 5.8 s (CPU) or 2.9 s (CUDA); Foldseek `createdb` 9.1 s. Featurizing
the zerop 0PDBv4 database with the Python reference takes about 6 min on 16 cores.

## Reading the result

- **Size:** the compact store is about 10× smaller than 0PDBv4 and smaller than Foldseek's database,
  with the same retrieval accuracy as zerop. On this 1.9M-residue set, the fixed dictionary and
  models add about 1 B/res; on a 5.4M-residue AFDB50 sample the store needs 6.9 B/res.
- **Speed:** the compact modes add a fixed cost per query batch (the 8-bit scan plus recomputing the
  candidates) on top of the stock search. That costs 1.02× on the CPU
  and 1.10× on CUDA on SCOPe40; the first version of the scan cost 1.25× and 1.5×. The stock search step
  varies by a few seconds between runs.
- **Scaling:** the recompute cost depends on the shortlist size, not the database size, while the
  storage saving grows with the database.
- **Searching many times:** expanding the whole store once into a full 0PDBv4 database costs about
  what the expand step above costs (4.4 s here, about 1.5M residues/s on the CPU and 3.4M on CUDA).
  After that, searches run at mode A/B speed.

## Reproduce

```bash
python benchmarks/compact_bench/prepare_scope40.py scope40/pdb scop_lookup.fix.tsv prep   # pdb/<id>.pdb links
python scripts/export_compact_tables.py tables
ZEROP_BIN=bin FOLDSEEK=foldseek ZC_TABLES=tables OMP_NUM_THREADS=16 \
  python benchmarks/compact_bench/run_bench.py prep scope40/pdb work /dev/shm/zcbench
```

`prepare_scope40.py` also writes the segment ids to `prep/set.seg.bin`, and `run_bench.py` passes
them to `zerop_compact build` with `--seg`. The compact DB size counts `.zf`, `.zoff`, `.zdict`,
`.zmod`, `.sq8`, `.sq8p` and `.sq8x`.

`results_scope40.json` holds the full numbers of the run above. It was produced before these
changes and has not been re-run.
