# exp/final: the full pipeline through the engine on lossy-coordinate DBs (SCOPe40, measured 2026-12-14)

This combines exp/combo (lossy coordinates, CSLS, 3D gate, `--vec3d --tm-fast1`) with exp/stage1 (ITQ sign-bit Stage-1, CSLS, two-step
residue-code histograms). It is the first real engine run of that combination (`--cands-tsv`). Earlier exp/stage1 numbers came from a
score matrix.

**Setting (differs from exp/combo).** Targets: all 11,211 entries of the lossy DB. Their 55-D descriptors, 512-D vectors, ITQ bits, r_t,
residue codes and histograms all come from the decoded sph0.3 / sph0.45 C-alpha. Queries: the 2,000-query subset, each with its **own
original structure** (original descriptors, 512-D vector and CA, used in Stage 1, 2 and 3). exp/combo used lossy queries (symmetric).
The engine takes `--cands-tsv` queries by name from the target DB. So each DB (`db/<x>/db`, built by `build_db.py`) holds the 11,211 lossy
entries plus 2,000 extra entries named `QQ_<name>` with the original arrays. The QQ_ entries never appear as targets, and the query's own
lossy copy is excluded from its shortlist (self-exclusion). `run.py` strips the `QQ_` prefix before evaluation.
Evaluation uses the harness evaluator on the 2,000 subset and on held-out half B (`exp/accuracy/q_sub_B.txt`, 1,026 queries). Threads: 4,
normal priority. CPU-s is user+sys of the engine process (`os.wait4`). Every row uses gate `sqrt_minl` 43.3 + `--vec3d --tm-fast1`, except
row 6.

## Table

| row | ROC5 fam/sf/fold (2000 q) | sens@FDR 1/5/10 | half B ROC5 | half B sens@FDR 1/5/10 | engine CPU-s | 3D frac | overlap with stock top-1000 (mean/min) | B/res L=174 | B/res L=268 |
|---|---|---|---|---|---|---|---|---|---|
| 1 sph0.3, aa, ITQ-256+CSLS, K=1000 | 0.908/0.653/0.227 | 0.144/0.414/0.480 | 0.905/0.650/0.250 | 0.258/0.389/0.442 | 154 | 0.242 | 0.700/0.432 | 1.566 | 1.498 |
| 2 sph0.3, aa, ITQ-511+CSLS, K=1000 | 0.912/0.658/0.228 | 0.142/0.415/0.482 | 0.908/0.657/0.249 | 0.258/0.390/0.444 | 159 | 0.245 | 0.719/0.444 | 1.750 | 1.617 |
| 3a = 2 + two-step hist (M=3000), K=300 | 0.905/0.639/0.226 | 0.142/0.409/0.469 | 0.897/0.636/0.245 | 0.258/0.387/0.438 | **63** | 0.402 | 0.239/0.098 (of 0.300 max) | 1.762 | 1.625 |
| **3b = 2 + two-step hist (M=3000), K=1000** | **0.923/0.681/0.238** | 0.144/0.421/0.489 | **0.919/0.676/0.261** | 0.261/0.396/0.451 | 164 | 0.250 | 0.604/0.311 | 1.762 | 1.625 |
| 4-1 = 1, aa-weight 0 | 0.900/0.643/0.225 | 0.131/0.399/0.466 | 0.894/0.641/0.245 | 0.243/0.375/0.426 | 164 | 0.278 | 0.700/0.432 | 1.036 | 0.968 |
| 4-1' = 1, aa-weight 0, comp-bias off | identical (byte-identical TSV) | | | | 165 | 0.278 | | 1.036 | 0.968 |
| 4-2 = 2, aa-weight 0 | 0.904/0.648/0.226 | 0.131/0.400/0.468 | 0.897/0.649/0.245 | 0.244/0.376/0.427 | 166 | 0.281 | 0.719/0.444 | 1.220 | 1.087 |
| 4-3a = 3a, aa-weight 0 | 0.898/0.630/0.223 | 0.131/0.395/0.456 | 0.889/0.630/0.241 | 0.243/0.374/0.424 | 64 | 0.438 | 0.239/0.098 | 1.232 | 1.095 |
| **4-3b = 3b, aa-weight 0** | **0.914/0.669/0.236** | 0.131/0.405/0.474 | **0.908/0.666/0.256** | 0.246/0.381/0.434 | 168 | 0.286 | 0.604/0.311 | 1.232 | 1.095 |
| **5 sph0.45, aa, two-step, K=1000** | **0.923/0.675/0.236** | 0.157/0.423/0.491 | 0.920/0.668/0.260 | 0.261/0.398/0.453 | 156 | 0.249 | 0.602/0.298 | 1.641 | 1.504 |
| **5 sph0.45, aa-weight 0, two-step, K=1000** | **0.913/0.666/0.233** | 0.142/0.406/0.475 | 0.908/0.662/0.257 | 0.248/0.383/0.435 | 162 | 0.285 | 0.602/0.298 | **1.111** | **0.974** |
| 5 sph0.45, aa, two-step, K=300 | 0.903/0.634/0.223 | 0.155/0.409/0.470 | 0.895/0.628/0.243 | 0.258/0.388/0.439 | 59 | 0.400 | 0.239/0.103 | 1.641 | 1.504 |
| 6 stock (engine fp16 Stage-1, K=1000, no gate), re-run back to back | 0.899/0.640/0.215 | 0.151/0.412/0.476 | 0.894/0.641/0.231 | 0.255/0.385/0.435 | **361** | 0.992 | 1 | 12.89 | 10.82 |

(The overlap column is |shortlist ∩ stock top-1000| / 1000. A K=300 list can reach at most 0.300, so 0.239 means 80% of the K=300 list
lies inside the stock top-1000.)

Noise: 95% CI half-width is about 0.01 ROC5 on the subset (larger on B). Every row with ITQ, CSLS and amino acids (1, 2, 3b, 5) beats or
equals stock on ROC5 at all three levels, on both query sets. The aa-free rows at K=1000 (4-2, 4-3b, 5-aa0) also match or beat stock on
ROC5, but they lose about 0.01-0.02 in sens@FDR 1/5/10 against stock. K=300 rows equal stock's ROC5 within noise at 0.16-0.17x the CPU.
Row 4-1 (aa-free, 32 B Stage-1) ties stock on ROC5 but is worse on sens@FDR.

### Storage accounting (B/res = coords + aa + (Stage-1 bytes + 2 B r_t) / L)
- Coordinates: sph0.3 0.841 B/res, sph0.45 0.720 B/res (`exp/coords/logs_s3enc.txt`; RMSD 0.161 / 0.232 Å, measured again in `build_*.log`).
- Amino acids: 0.53 B/res when aa-weight > 0, 0 when aa-weight = 0 (see the comp-bias check).
- Stage-1: ITQ-256 = 32 B/entry, ITQ-511 = 64 B/entry. r_t: 2 B/entry (fp16). The two-step rows (3a/3b/4-3a/4-3b/5) need two r_t
  values (ITQ-511 space and fusion space), so they are counted as 64 + 2 + 2 = 68 B/entry (+0.011 / +0.007 B/res vs the first version of
  this table). Rows 1, 2, 4-1, 4-2 count 1 r_t.
- Residue codes and histograms: **0 bytes**. They are derived at load or query time from the decoded coordinates (descriptor → nearest of
  256 k-means centroids). The centroids (256×55 fp32 = 56 KB), ITQ rotation (512×511 fp32 ≈ 1 MB) and histogram centring means are per-DB
  constants, negligible per entry.
- Not counted: the engine DB files used to measure CPU-s still store int8 descriptors (55 B/res) and fp16 tier0. The DB files are larger
  than the accounted store, which assumes descriptors are recomputed from decoded coordinates.
- Stock: upstream plan, 6 B/res CA + 1 B/res aa + 1024 B/entry fp16 Stage-1.

### Costs NOT included in the engine CPU-s (reported separately)
- **Recomputing descriptors from decoded coordinates.** Measured in exp/coords (`t_featspeed.py`, RESULTS §5): reference Python featurizer
  + pooling at 19.6k res/s per thread (about 51 µs/res; 32k res/s on a quieter machine). Here: `featurize_all` on 4 processes took 16.9 s
  (sph0.3) and 14.9 s (sph0.45) wall for 1.95 M residues, i.e. about 60-68 CPU-s for the whole DB. Done once at load, that is 30-35 µs/res
  of CPU, comparable to a third of the stock engine time on SCOPe. Done per query on the K=1000 shortlist instead (no cache), it costs
  1000 × 174 res × 51 µs ≈ 9 CPU-s per query, about 50x the search itself. Codec decoding is estimated at 30-60 ns/res in C++ (not
  measured). Residue-code assignment is 55×256 MACs per residue, small but not timed.
- **Stage-1 scan + CSLS + two-step re-rank.** Computed in numpy in `stage1.py` (whole script 45 s wall incl. ITQ/k-means fitting and r_t;
  not a timing figure). Estimate from exp/stage1's scanbench (measured on synthetic 1 M entries): asymmetric ITQ-511 via 4-bit LUT
  fast-scan is 4.3 ms/query/1M on one core, so 0.05 ms/query on 11k entries (≈0.1 CPU-s for 2,000 queries). Step 2 (histogram re-rank of
  M=3000) is about M·L·1.9 ns ≈ 1 ms/query (≈2 CPU-s for 2,000). Both are negligible on SCOPe. At 54 M entries the ITQ-511 scan is about
  0.23 s/query/core (extrapolated).
- Build-time costs: the r_t 200-NN pass (all-vs-all in ITQ space and in the fusion space). On SCOPe this is seconds in numpy. At 54 M it
  needs approximate kNN (not tested).

## Unsupervised fits (no labels)
- ITQ-511 / ITQ-256 (`exp/stage1/vq.py: itq_fit`, PCA + 50 ITQ iterations): fitted on the **decoded** 512-D vectors of a random half of the
  11,211 DB entries (`np.random.default_rng(0).permutation(N)[:N//2]`, the same half exp/stage1 used).
- k-means alphabet (K=256, spherical): fitted on **decoded** 55-D descriptors from the residues of another random half (rng(1)), 20 iterations
  on a 400k-residue sample, then 5 on all of that half (same recipe as exp/stage1 `s4_codes.py`). Mean cos(descriptor, centroid) is 0.856
  for decoded DB residues and 0.856 for the original-structure query residues. The alphabet transfers from decoded to original coordinates.
- Histogram centring means: decoded DB histograms of half rng(0). Fusion scales: std of query × DB similarities over the 2,000 queries.
- Generalisation check (row 3b): queries whose domain was in the k-means half score 0.915/0.660 fam/sf, and held-out ones 0.931/0.704. For
  the ITQ half: 0.919/0.685 in, 0.927/0.677 out. No sign of fitting to the queries (the split differences are query-set difficulty).

## Verification
- **Shortlists differ from stock** (overlap column). ITQ+CSLS keeps 70-72% of stock top-1000 (min 43-44%). The two-step K=1000 list keeps
  60% (min 30%) and still scores higher.
- **Gate fraction** from `--timing-json` (`total_3d_calls / total_pairs`): 24-25% of pairs rescored in 3D with amino acids, 28-29% at
  aa-weight 0, and 40-44% at K=300 (a K=300 list is denser in true hits). Stock 99.2%.
- **Harness re-evaluation:** `venv/bin/python harness/frontier.py eval exp/final/runs/r3_sph03_two_K1000.tsv sub` gives
  0.923/0.681/0.238 ; 0.144/0.421/0.489, which matches the table.
- **Comparison with exp/stage1's stock score matrix.** `stage1.py` also scores each lossy-derived shortlist on exp/stage1's stock
  all-pairs table (stock DB Stage 2/3, no gate). sph0.3: ITQ-256+CSLS 0.912/0.655/0.230, ITQ-511+CSLS 0.916/0.660/0.231, two-step K=300
  0.908/0.641/0.228, two-step K=1000 0.925/0.683/0.241. sph0.45 is within 0.002 of these. exp/stage1 on the stock DB gave
  0.913/0.658/0.232, 0.917/0.661/0.232, 0.909/0.648/0.230 and 0.926/0.683/0.240. **Stage-1 built from lossy decoded coordinates loses
  ≤0.007 ROC5.** The real engine rows are another 0.001-0.004 lower, from the gate and the lossy Stage-2/3 targets.
  **No ROC5 number in my table beats the score-matrix figure.** One number does: sens@FDR1 on sph0.45 (0.157 / 0.155) beats the stock DB's
  0.150. The same shortlist on the stock table gives 0.150, so the difference comes from the lossy-target Stage-2/3 scores. Pooled
  sens@FDR1 depends on very few top-scoring decoys. sph0.3 gives 0.144 on the same lists, so I treat it as noise in a fragile metric, not
  a gain. I did not investigate further.
- **--comp-bias at aa-weight 0.** The engine still *reads* the amino-acid column for comp-bias. But it computes the bias from a substitution
  matrix scaled by aa-weight (`build_stock_submat(aa_weight)`), so at aa-weight 0 every bias is 0. Measured: rows 4-1 and 4-1' (comp-bias
  off) produce **byte-identical** hit files. The aa-weight-0 rows therefore need no stored sequence. The engine's DB format still has an aa
  column, which can be filled with a constant.

## Exact commands (TMPDIR=<testbed>/tmp/final, OMP/OPENBLAS_NUM_THREADS=4, cwd exp/final)
```
../../venv/bin/python build_db.py sph0.3      # decode -> featurize (4 procs) -> DB with lossy targets + QQ_ original queries
../../venv/bin/python build_db.py sph0.45
../../venv/bin/python stage1.py sph0.3        # ITQ/k-means fits, r_t, cands_*.tsv, table-e2e check (stage1_sph0.3.log)
G="--vec3d --tm-fast1 --gate-enable --gate-mode sqrt_minl --gate-thresh 43.3"
../../venv/bin/python run.py r1_sph03_itq256 sph0.3 cands_itq256_csls_K1000.tsv 1000 $G
./run_rows.sh                                 # stage1.py sph0.45 + all other rows (run_rows.log)
../../venv/bin/python make_table.py           # table.md
```
Engine command (from `runs/<tag>.log`): `zerop/bin/sw_fast_0p_mmap search data/prep/queries_sub.txt exp/final/db/<db>/db runs/<tag>.raw.tsv
--topk K --max-out K --threads 4 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev
--comp-bias --rescore3d --timing-json runs/<tag>.timing.json --cands-tsv db/<db>/<cands> --vec3d --tm-fast1 --gate-enable --gate-mode
sqrt_minl --gate-thresh 43.3 [--aa-weight 0]`. NOCB=1 drops `--comp-bias`. Row 6 is the same without `--cands-tsv`/gate flags on
`data/prep/db/scope40`.
Files: `runs/<tag>.json` (all metrics, CPU, gate, overlap), `db/<db>/stage1_info.json`, `db/<db>/cands_*.tsv`, `rt_*.npy`, `cent_K256.npy`.
`cache/` decoded descriptors were deleted after the runs (`build_db.py` regenerates them in about 20 s); `cache/c_sph_0.45_recovered.npz` is kept (see addendum).

## Not done / caveats
- Single runs; CPU-s is noisy (stock took 361 CPU-s now vs 551 in exp/combo under heavier load). The stock and lossy rows were run back
  to back in one batch.
- Row 5 used the best design (two-step) only. ITQ-only rows were not run on sph0.45. The stage1 table-e2e for sph0.45 ITQ-256/511 matches
  sph0.3 within 0.002.
- The one-step fusion list (`cands_fusion_onestep_K1000.tsv`) was written but not run in the engine.
- No run on all 11,211 queries. No gate-off run on the lossy DBs.
- On-the-fly descriptor recompute and the Stage-1 scan are not in CPU-s (see above). The stored DB still holds int8 descriptors.
- At 54 M entries: M=3000 is 27% of SCOPe40 but 0.006% of AFDB, so the two-step gain is unmeasured there. The r_t kNN passes need
  approximate kNN. Recomputing descriptors needs a C++ featurizer at about 1.5 M res/s/thread.

## Addendum: confirmation on all 11,211 queries (run_all.sh, run_all.log)

The three rows repeated with every SCOPe40 domain as a query (targets: all 11,211, self excluded). New DBs `db/sph0.3_all`,
`db/sph0.45_all` hold the lossy targets plus `QQ_` copies of all 11,211 queries with their original structure. `stage1.py <db> all`
rebuilds the Stage-1 lists. The ITQ, k-means and centring fits are the same as before, because they depend only on the decoded DB halves
and fixed seeds. The fusion scales (std of query × DB similarities) are recomputed over all 11,211 queries. Half B = queries whose
superfamily is "B" in `exp/accuracy/split_sf.tsv` (5,940 domains, 4,807 of which have a family-level positive). Evaluator: harness
`evaluate_subset`, class sizes over all domains. 4 threads, normal priority. CPU-s = engine user+sys.

| row | all queries ROC5 fam/sf/fold | all sens@FDR 1/5/10 | half B ROC5 fam/sf/fold | half B sens@FDR 1/5/10 | engine CPU-s | 3D frac | B/res L=174 / 268 |
|---|---|---|---|---|---|---|---|
| 6 stock (engine fp16 Stage-1, K=1000, no gate) | 0.887/0.622/0.204 | 0.221/0.394/0.452 | 0.882/0.612/0.217 | 0.233/0.364/0.414 | 2000 | 0.991 | 12.89 / 10.82 |
| 3b sph0.3, aa, ITQ-511+CSLS+two-step (M=3000), K=1000 | **0.912/0.664/0.227** | 0.222/0.405/0.467 | **0.907/0.649/0.248** | 0.238/0.376/0.430 | **850** | 0.249 | 1.762 / 1.625 |
| 5 sph0.45, aa-weight 0, two-step, K=1000 | 0.902/0.653/0.225 | 0.202/0.390/0.454 | 0.897/0.640/0.248 | 0.220/0.362/0.416 | 907 | 0.284 | **1.111 / 0.974** |

- The subset results hold on all queries. Row 3b: +0.025/+0.042/+0.023 ROC5 over stock (subset: +0.024/+0.041/+0.023), half B
  +0.025/+0.037/+0.031. sens@FDR is equal or better at all three levels. CPU 0.43x of stock.
- The compact aa-free row: ROC5 +0.015/+0.031/+0.021 over stock (half B +0.015/+0.028/+0.031). It is **worse at sens@FDR 1% (−0.019,
  half B −0.013)**, about equal at 5% (−0.004 / −0.002) and 10% (+0.002 / +0.002). CPU 0.45x.
- Absolute values on all queries are lower than on the 2,000 subset for every method, stock included. The query mix differs, so compare
  only within this table.
- Gate fraction (`total_3d_calls / total_pairs` from `--timing-json`): 24.9% (3b), 28.4% (compact), 99.1% (stock).
- Recovery note: `exp/coords/decoded/c_sph_0.45_0.2_b8_e3.npz` was deleted by exp/coords between my two batches. I recovered the decoded
  sph0.45 CA from `exp/combo/db/sph0.45/db.ca` (float32 SoA per entry at res_off, in input order) into
  `cache/c_sph_0.45_recovered.npz`. The recovery is bit-exact: the same procedure on sph0.3 gives max difference 0 to its npz, and the
  recovered sph0.45 RMSD to the original is 0.232054000892629 Å, identical to before. `build_db.py` falls back to that file.
- The CPU-s exclusions from the main section apply here too: no descriptor recompute, and no Stage-1 scan/re-rank in the CPU-s.
- Single runs; the machine load was about 12-13.
