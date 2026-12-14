# exp/combo: combined candidate pipeline, SCOPe40, 2,000-query subset

All numbers below were measured in this directory on 2026-12-14. Targets are all 11,211 domains, queries are `data/prep/queries_sub.txt`, and
search used 4 threads at normal priority. The evaluator is the harness evaluator (`frontier.evaluate_tsv`). For half B, the same evaluator is
restricted to `exp/accuracy/q_sub_B.txt` (1,026 queries); class sizes count all domains, so B matches exp/accuracy's B columns.
CPU-s is user+sys of the engine process (`os.wait4` rusage), i.e. Stage 1 + Stage 2 + 3D for 2,000 queries. Wall time is not reported
because the machine was at load 27-37.

## Table

| row | coords B/res | aa B/res | shortlist | gate thr | ROC5 fam/sf/fold (2000 q) | sens@FDR 1/5/10 | **half B ROC5** | half B sens@FDR | CPU-s | 3D calls / pairs | B/res, fp16 Stage-1 | B/res, 32 B Stage-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock (re-run here) | 6.0 (upstream int16 plan) | 1.0 | stock top-1000 | off | 0.899/0.640/0.215 | 0.151/0.412/0.476 | 0.894/0.641/0.231 | 0.255/0.385/0.435 | 551 | 99.2% | 12.89 | 7.18 |
| a  stock DB + CSLS + gate + vec3d/tm-fast1 | 6.0 | 1.0 | CSLS 1000 | 43.3 | 0.913/0.657/0.227 | 0.149/0.417/0.483 | 0.909/0.655/0.248 | 0.258/0.392/0.444 | 216 | 24.8% | 12.90 | 7.20 |
| a2 as a, K=2000 | 6.0 | 1.0 | CSLS 2000 | 43.3 | 0.926/0.681/0.237 | 0.150/0.423/0.491 | 0.924/0.678/0.260 | 0.260/0.397/0.449 | 280 | 16.8% | 12.90 | 7.20 |
| b  sph0.3 coords + a | 0.841 | 0.53 | CSLS 1000 | 43.3 | 0.912/0.658/0.224 | 0.146/0.417/0.480 | 0.909/0.654/0.247 | 0.256/0.392/0.441 | 184 | 24.9% | 7.27 | 1.57 |
| c  b + aa-weight 0 (coords only) | 0.841 | 0 | CSLS 1000 | 43.3 | 0.905/0.649/0.221 | 0.139/0.399/0.466 | 0.899/0.647/0.241 | 0.243/0.377/0.426 | 196 | 28.6% | 6.74 | **1.04** |
| d  b, K=2000 | 0.841 | 0.53 | CSLS 2000 | 43.3 | 0.925/0.681/0.233 | 0.146/0.421/0.490 | **0.923/0.676/0.258** | 0.259/0.398/0.448 | 323 | 16.9% | 7.27 | 1.57 |
| d  c, K=2000 | 0.841 | 0 | CSLS 2000 | 43.3 | 0.917/0.671/0.230 | 0.140/0.405/0.475 | 0.913/0.669/0.252 | 0.247/0.382/0.433 | 347 | 20.0% | 6.74 | 1.04 |
| d  b, K=2000 | 0.841 | 0.53 | CSLS 2000 | 52 | 0.922/0.672/0.225 | 0.146/0.421/0.490 | 0.919/0.667/0.249 | 0.259/0.398/0.448 | 275 | 9.8% | 7.27 | 1.57 |
| d  c, K=2000 | 0.841 | 0 | CSLS 2000 | 52 | 0.913/0.662/0.223 | 0.140/0.405/0.475 | 0.907/0.659/0.245 | 0.247/0.382/0.433 | 269 | 11.5% | 6.74 | 1.04 |
| e  c with sph0.45 coords | 0.720 | 0 | CSLS 1000 | 43.3 | 0.902/0.644/0.223 | 0.149/0.398/0.466 | 0.895/0.645/0.245 | 0.239/0.376/0.428 | 164 | 28.1% | 6.62 | **0.92** |

Reference numbers. Stock at 476 CPU-s comes from another agent's run; my re-run under the current load used 551 CPU-s. CSLS K=1000 without a
gate scores 0.912/0.659/0.249 on half B (exp/accuracy).

### How storage is counted (B/res at SCOPe mean L=174)
- Coordinates: the codec's measured rate from `exp/coords/logs_s3enc.txt`. sph0.3 = 6.724 bit/res = 0.841 B/res (RMSD 0.161 Å);
  sph0.45 = 5.762 bit/res = 0.720 B/res (RMSD 0.232 Å). The stock rows use upstream's delta-int16 plan (6 B/res) plus aa at 1 B/res,
  not the much larger test DB files.
- Amino acids: 0.53 B/res when aa-weight > 0 (4.2 bits). The engine still reads the aa column in rows c and e, but with weight 0 its
  values do not change the score; see the caveat below on `--comp-bias`.
- Stage-1: fp16 512-D = 1024 B/entry = 5.885 B/res. The "32 B Stage-1" column is a hypothetical 32 B/entry (0.184 B/res). Stage-1 at 32 B
  was **not** run here, so that column is storage arithmetic only and assumes Stage-1 accuracy holds at 32 B.
- r_t: 2 B/entry = 0.011 B/res (CSLS rows only).
- Descriptors (55-D) are not counted, because they are recomputed from the decoded coordinates. **Caveat:** the measured CPU-s comes from a DB
  that stores int8 descriptors. It does not include recomputing them on the fly. The reference Python featurizer took 19.8 s wall × 4 processes
  (~80 CPU-s) for all 11,211 entries (`build_sph0.3.log`). At query time only the shortlisted targets need it, or a cache.
- Per entry, at 54M entries: r_t needs 108 MB total (fp16) and fp16 Stage-1 needs 55 GB. The r_t computation (mean cos to the 200 nearest
  entries) is an all-vs-all kNN over the DB. At 54M it needs approximate kNN or a sample (not tested here).

## Checks
- **The CSLS shortlist really changes.** Mean per-query overlap of the CSLS top-1000 with stock top-1000 (targets of
  `baseline/sub_r3d1.tsv`; `overlap.py`):
  stock DB 0.815 (min 0.628); sph0.3 DB 0.782 (min 0.545); sph0.45 0.768. CSLS top-2000 contains 0.994 (stock) and 0.982 (sph0.3)
  of the stock top-1000. My stock-DB r_t (fp16-rounded vectors) differs from `exp/accuracy/tier0_rt_k200.npy` by at most 0.004. The two
  candidate files overlap 0.999.
- **Lossy DBs use their own Stage-1.** For sph0.3 and sph0.45, the 512-D vectors, r_t and the candidates were recomputed from that DB's own
  vectors (`build.py`). Queries come from the same lossy DB (symmetric setting).
- **Gate fraction**, from `--timing-json` `total_3d_calls / total_pairs`: 24.8% of pairs rescored in 3D at 43.3 with K=1000 (75% skipped),
  16.8-20.0% at K=2000, and 9.8-11.5% at threshold 52.
- **The `--aa-weight 0` override works.** It comes after the harness's `--aa-weight 1.4` on the command line. The timing JSON shows
  `aa_weight` 0 for rows c/d/e, and their scores differ.
- **Harness re-evaluation:** `venv/bin/python harness/frontier.py eval exp/combo/runs/a_stock_csls1k_gate.tsv sub` gives
  0.913/0.657/0.227 ; 0.149/0.417/0.483, and `.../c_sph03_aa0_csls1k_g43.tsv` gives 0.905/0.649/0.221 ; 0.139/0.399/0.466.
  Both match the table.

## Commands (TMPDIR=<testbed>/tmp/combo, OMP/OPENBLAS_NUM_THREADS=4)
```
venv/bin/python exp/combo/build.py stock      # r_t + CSLS cands (K=1000, 2000) from set.tier0 (fp16-rounded)
venv/bin/python exp/combo/build.py sph0.3     # decoded CA -> featurize (exp/coords/evallib.featurize_all, 4 procs) -> make_db -> r_t -> cands
venv/bin/python exp/combo/build.py sph0.45
venv/bin/python exp/combo/run.py stock_ref stock stock
venv/bin/python exp/combo/run.py a_stock_csls1k_gate stock 1000 --gate-enable --gate-mode sqrt_minl --gate-thresh 43.3 --vec3d --tm-fast1
exp/combo/run_rows.sh                         # rows b, c, d (x4), e, a2
venv/bin/python exp/combo/halves.py runs/<tag>.tsv ; venv/bin/python exp/combo/make_table.py ; python3 exp/combo/overlap.py CANDS REF
```
Engine command (from `runs/<tag>.log`): `zerop/bin/sw_fast_0p_mmap search data/prep/queries_sub.txt <db> runs/<tag>.tsv --topk K --max-out K
--threads 4 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d
--timing-json runs/<tag>.timing.json --cands-tsv db/<db>/cands_K<K>.tsv --vec3d --tm-fast1 --gate-enable --gate-mode sqrt_minl --gate-thresh T [--aa-weight 0]`.

## What I could not do / caveats
- No run without the gate on the lossy DB, so the gate's cost on sph DBs is not isolated. It is inferred from stock: CSLS alone gives
  0.912/0.659/0.249 on B, and row a gives 0.909/0.655/0.248, within noise.
- Stage-1 at 32 B/entry was not tested, so the 1.04 / 0.92 B/res totals are arithmetic only.
- On-the-fly descriptor recompute is not in the CPU-s (see above).
- All CPU-s come from single runs on a heavily loaded machine. The stock re-run took 551 CPU-s here vs 476 elsewhere, so expect about ±15%.
- With aa-weight 0, `--comp-bias` was left on. If it reads aa, a truly aa-free DB would behave slightly differently (not checked).
- Not run on all 11,211 queries.
