# Phase 1: does the shortlist survive scale? (status: DRAFT 19:20, 7.5 M / clusters / contamination pending)

All numbers measured on SCOPe40 TEST-fold queries (7,814), recall of exclusive SCOPe positives (family / superfamily
excl. family / fold excl. superfamily) within the top B of the Stage-1 ranking. Distractors: nested random subsets
of the AFDB50 sample (`data/afdb50_sample`, 7.50 M entries, v6 models). Every fitted part (3Di vector model, ITQ
rotation, PCA basis, PQ codebooks) is trained on SCOPe DEV folds (+ 100k AFDB entries for PQ/PCA where noted).
Scripts: `scope_recall.py` (1a), `scale_recall.py` (1b), `contam.py` (1c), `extrap.py`, `summarize.py`.

## 1a. Plain SCOPe40 (11,202 entries), recall @1000 / @5000

| design | bytes/entry | recall @1000 | recall @5000 |
|---|---|---|---|
| t0 (stock 0p) | 1024 | 0.924/0.773/0.583 (= gate reference) | 0.990/0.965/0.916 |
| t0 + CSLS | 1024 | 0.948/0.816/0.661 | 0.994/0.976/0.945 |
| z3 alone | 256 | 0.932/0.809/0.652 | 0.995/0.983/0.975 |
| t0 + 0.5 z3 (summed) | 1280 | 0.960/0.854/0.698 | 0.997/0.985/0.975 |
| t0 + 0.5 z3 + CSLS | 1280 | 0.971/0.886/0.763 | 0.997/0.988/0.980 |
| ITQ-512 asym + CSLS | 64 | 0.969/0.879/0.761 | 0.997/0.986/0.980 |
| ITQ-256 asym + CSLS | 32 | 0.965/0.870/0.752 | 0.996/0.986/0.979 |

The 3Di vector carries independent signal; CSLS (hubness correction) adds more; 64-B sign codes with asymmetric
scoring lose almost nothing. Cα-only 3Di: 0.971/0.884/0.762 (89 % letter agreement with full-backbone 3Di).

## 1b. With AFDB distractors (recall @1000 / @5000)

TABLE_1B

r_t from a sample: CSLS uses the mean of the 5 largest similarities to a fixed random 20,000-entry reference sample
(0.4 % of 5 M). On plain SCOPe it equals the full k = 50 version (0.971/0.884/0.771 vs 0.971/0.886/0.763), and at
5 M it still adds +0.07 superfamily recall @1000: the sampled r_t works.

## Extrapolation to 54 M (recall linear in log10 N, fit over 0.5-5/7.5 M)

TABLE_EXTRAP

## 1c. Contamination: AFDB "distractors" that are homologs

TABLE_1C

## Fallbacks

- **Two-level index** (plan's fallback): coarse 64 B ITQ-512 sign codes (or 128 B PCA int8) + r_t over all entries,
  top 0.1 % (≥ 5,000) reranked with the full summed vector. Its recall is bounded by the full vector's, so it
  solves the bytes/entry condition, not the recall drop. Measured: TABLE_2LVL
- **Several vectors per protein** (per segment / 100-residue window, max-sim): aimed at multi-domain *targets*.
  In this benchmark the queries and the labelled positives are single SCOPe domains, so windows cannot raise
  the score of a labelled positive; they can only add high-scoring windows of AFDB proteins. Those windows are
  mostly real domain homologs (a SCOPe domain's relatives inside multi-domain AFDB proteins), i.e. exactly the
  "contamination" of 1c, which counts as a miss here. Multi-vector therefore cannot help the gate metric by
  construction, while it can help the real use case (finding domain homologs inside long AFDB entries). It is
  deferred until an AFDB-homolog recall metric exists (1c labels), not tested here.

## Gate decision

GATE
