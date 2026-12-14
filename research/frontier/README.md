# Frontier experiments (2026-12-14)

Raw material behind `docs/FRONTIER_PLAN.md`: the reports, scripts, logs and small data of one day of
experiments on SCOPe40. This is a research archive, not maintained code. Nothing here was re-tested
before it was committed, and scripts were written by automated agents for a single machine.

Paths were rewritten: `$TESTBED` is the working directory that held `zerop/` (a clone of this repo),
`data/`, `harness/` and `exp/`; `$FOLDSEEK_BIN` is a Foldseek binary (version 463739e).

## Where to start

| Path | Content |
|---|---|
| `BRIEF.md` | rules and layout every experiment followed |
| `harness/frontier.py` | builds databases, runs the stock engine, evaluates ROC5 and sens@FDR |
| `exp/final/RESULTS.md` | the combined pipeline, 2,000-query subset and all 11,211 queries |
| `exp/combo/RESULTS.md` | lossy coordinates + CSLS shortlist + rescoring gate |
| `exp/stage1/RESULTS.md` | Stage-1 index: shortlist size, sign bits (ITQ), CSLS, code histograms, two-step |
| `exp/coords/RESULTS.md` | lossy coordinate codec prototype (Python), rate against accuracy |
| `exp/accuracy/RESULTS.md` | CSLS, calibration, re-ranking, negative results; A/B split of superfamilies |
| `exp/alphabet/RESULTS.md` | descriptor alphabets (negative as a storage format) |
| `exp/baselines/RESULTS.md` | Foldseek, upstream `.ca_d16`, sizes |
| `exp/speed/RESULTS.md` | CPU profile and code-profile kernel; **out of date**, later numbers are in `exp/speed/runs/*.jsonl` |
| `exp/codec/` | unfinished C++ codec with a real rANS coder (`src/`, logs in `logs/`); no report, not reviewed |
| `exp/gpu/` | CUDA build and CPU reference runs only; no GPU measurement was completed |

## Not included (too large; regenerate)

- SCOPe40 structures and the prepared set (`benchmarks/compact_bench/prepare_scope40.py`).
- Databases, hit TSVs, the saved 2,000 × 11,210 score matrix (`exp/stage1/cache`), decoded coordinate sets
  (`exp/coords/decoded/*.npz`, about 4 minutes per setting with `exp/coords/s3_codec.py`), codec model files.

## Included small data

- `data/queries_sub.txt`: the 2,000-query subset (seed 20261214).
- `exp/accuracy/split_sf.tsv`, `q_sub_A.txt`, `q_sub_B.txt`: superfamily halves used for held-out reporting.
- `exp/accuracy/tier0_rt_k200.npy`: CSLS term per SCOPe40 entry.
- `exp/alphabet/codebooks/`: k-means, PQ and RVQ codebooks for the 55-D descriptors.
