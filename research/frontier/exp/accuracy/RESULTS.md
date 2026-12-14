# accuracy: headroom above stock 0p without more per-residue storage

All numbers were measured on SCOPe40, with 11,211 targets and self hits excluded. The stock engine `zerop/bin/sw_fast_0p_mmap` uses the benchmark flags plus `--rescore3d`.
Metrics: ROC5 family/superfamily/fold ; pooled sens@FDR 1/5/10 % (the harness definition; my vectorised evaluator
`common.evaluate` reproduces `frontier.evaluate_tsv` exactly on `baseline/sub_r3d1.tsv`: see `check_eval.py`).

**Leakage protocol.** The superfamilies are split into halves A and B with `make_split.py` (seed 20261214). The split is in `split_sf.tsv`. The 2,000-query
subset holds 974 A queries and 1,026 B queries; all 11,211 queries split 5,271 A / 5,940 B. Every hyper-parameter (exponents, k, alpha, beta, ...) was
chosen on the **A** queries only. The **B** columns are held out, and each one stands next to stock on exactly the same B queries. Pooled
sens@FDR is pooled within each half, so the B numbers differ from the full-subset 0.151/0.412/0.476.

Stock on the subset (reproduced with `run_all.py sub`): 0.899/0.640/0.215 ; 0.151/0.412/0.476.
- Stock, half A: 0.905/0.639/0.197 ; 0.158/0.443/0.536
- **Stock, half B: 0.894/0.641/0.231 ; 0.255/0.385/0.435**  <- reference for every row below

## Main table (subset, held-out half B)

| idea | B: ROC5 fam/sf/fold | B: sens@FDR 1/5/10 | extra compute / query | extra storage | free params | 54M? |
|---|---|---|---|---|---|---|
| stock | 0.894/0.641/0.231 | 0.255/0.385/0.435 | – | – | – | – |
| **(5) per-query calibration: score / Lq^0.25** | 0.894/0.641/0.231 (identical, monotone per query) | **0.297/0.403/0.454** | none | 0 | 1 (g=0.25) | yes |
| (1) score = s1d·(lDDT·TM)^1 (instead of ^0.5) | 0.893/0.635/0.225 | 0.291/0.397/0.452 | none | 0 | 1 | yes |
| (1) score·(lDDT·TM)^0.75 / Lq^0.25 | 0.894/0.639/0.231 | 0.299/0.404/0.457 | none | 0 | 2 | yes |
| **(6) CSLS Stage-1 shortlist, K=1000** | **0.912/0.659/0.249** | 0.258/0.392/0.444 | ~0 (one subtract per target in Stage 1) | 1 scalar/entry (2 B/entry fp16, 0.0075 B/res at L=268) | k=200, beta=0.5 | yes (r_t from a sample, see below) |
| **CSLS K=1000 + /Lq^0.25** | **0.912/0.659/0.249** | **0.301/0.409/0.463** | ~0 | 2 B/entry | 3 | yes |
| CSLS K=500 (half the Stage-2 work) | 0.895/0.628/0.238 | 0.253/0.382/0.430 | **-50 % Stage 2** | 2 B/entry | 2 | yes |
| CSLS K=500 + /Lq^0.25 | 0.895/0.628/0.238 | 0.293/0.397/0.447 | -50 % Stage 2 | 2 B/entry | 3 | yes |
| **CSLS K=700 (+ /Lq^0.25)** | **0.902/0.645/0.245** | 0.255/0.387/0.438 (0.297/0.403/0.456) | **-30 % Stage 2** | 2 B/entry | 2 (3) | yes |
| stock K=700 (exact emulation) | 0.882/0.620/0.217 | 0.252/0.378/0.428 | -30 % | 0 | – | – |
| stock K=500 (same cost, exact emulation) | 0.872/0.595/0.210 | 0.248/0.372/0.418 | -50 % Stage 2 | 0 | – | – |
| stock K=2000 (measured, `--topk 2000`) | 0.918/0.671/0.250 | 0.259/0.393/0.444 | +100 % Stage 2 | 0 | – | yes, at 2x cost |
| (2) neighbourhood QE on the DB hit graph, full graph, k=10, a=1 | 0.902/0.666/0.263 | 0.220/0.378/0.427 | k×1000 graph look-ups | per-entry neighbour list (see below) | 2 | **no** (needs all-vs-all) |
| (2) same, graph cut to the top-100 per entry, + /Lq^0.25 | 0.902/0.666/0.260 | 0.288/0.402/0.457 | look-ups | ~500 B/entry (≈1.9 B/res) | 3 | no |
| (2) on the fly (k=5 neighbours × top R=100 candidates) | 0.898/0.660/0.246 | 0.239/0.383/0.426 | +500 SW/query (+50 %) | 0 | 3 | yes, but weak |
| (2) CSLS shortlist + full-graph QE k=5, a=0.5, + /Lq^0.25 | 0.920/0.679/0.270 | 0.304/0.419/0.467 | – | – | – | no (upper bound) |
| (2) free variant: Stage-1 cosine to the top-k hits (k=10, a=0.1) | 0.896/0.645/0.241 | 0.247/0.396/0.447 | 10k 512-D dots | 0 | 2 | yes; gain is noise level |
| (1) supervised logistic regression / gradient boosting on per-hit features | 0.890/0.629/0.215 (LR); 0.855/0.588/0.195 (HGB) | 0.279/0.378/0.435 (LR) | – | 0 | many | **does not transfer to held-out superfamilies** |

CSLS on all 11,211 queries (finalist): **not run.** The driver's wait-loop (`pgrep -f 'engine.py B'`) never released, and I ran out of the time-box. Stock on all queries (from `runs/all`): 0.887/0.622/0.204 ; 0.221/0.394/0.452. The candidate file `runs/cands_csls_all_K1000.tsv` is ready, so `run_csls_all.sh` (without the wait-loop) reproduces it.

## What each idea is, and the details

**(1) Score components** (`idea1_components.py`, `idea5_grid.py`, logs `idea1_sub.log`, `idea5_grid.log`). I took `--dump-pre3d`
(qlen, tlen, fwd, fwd−rev, Stage-1 cosine) and joined it with the final TSV (score, lDDT, TM). Stock is reproduced from these components
to within 0.05 (rounding). On ROC5, nothing in the family s1d^a·lDDT^b·TM^c·cos^w/len^g beats stock by more than the noise. The paper's
sqrt(lDDT·TM) is at the ROC5 optimum, and the Stage-1 cosine adds nothing. Length normalisation by target length hurts ROC5 (−0.02 sf). A higher
3D exponent (1 instead of 0.5) raises sens@FDR but costs 0.006 sf ROC5. Supervised re-scoring (`idea_learned.py`, `learned_sub.log`)
overfits to the training superfamilies and is worse on B. This is a useful negative result: there is no hidden signal in the per-hit
components.

**(5) Calibration.** ROC5 is per query, so only pooled sens@FDR can change. Dividing every score of a query by Lq^0.25 is
free and parameter-light, and it gives +0.042/+0.018/+0.019 sens@FDR on B (A: +0.044/+0.015/−0.006). Classic per-query null fitting fails badly: robust or
mean/std z-scores against ranks 20..1000 of the same list, and division by top-1, all give much lower sens@FDR. After 3D rescoring the tail is a mass near 0, so its
spread is meaningless. The absolute stock score is already fairly well calibrated across queries. E-value fitting on the 1D score (z(s1d)·sqrt(lDDT·TM))
helps only at 10 % FDR (0.466 vs 0.435) and hurts at 1 %.

**(6) CSLS hubness correction at Stage 1** (`stage1_recall.py`, `stage1_csls.py`, `stage1_csls2.py`, `stage1_hub2.py`, `write_csls_cands.py`).
Failure analysis (`failures.py`): Stage 1 (top-1000 cosine) already loses 7.4 % of the family, **30 % of the superfamily-level** and 28 % of the fold-level
positives. Of the superfamily positives that do reach Stage 2, 73 % land inside the 5-FP window. The missed ones have lower s1d, lDDT and TM than the top-5 false
positives, so rescoring cannot rescue them. The shortlist is therefore the main lever. I ranked Stage 1 by `cos(q,t) − 0.5·r_t`, where r_t is the
mean cosine of t to its 200 nearest DB entries (CSLS; beta=0.5 is the textbook CSLS weight, and k=200 was picked on A, with a plateau for k ≥ 200).
Shortlist recall@1000 fam/sf/fold on B goes from 0.916/0.681/0.685 to 0.940/0.715/0.722. The engine run through `--cands-tsv` (`runs/csls200_sub.tsv`)
gives **+0.018 on all three ROC5 levels on B**, with the same Stage-2 work. That is about two thirds of the gain of doubling K to 2000, at no cost.
The engine's own `--csls` option is hard-disabled ("csls = 0.0 strictly enforced"), so I emulated it with `--cands-tsv`.
- At 54M you cannot compute r_t exactly, but it is very robust to estimation from a random sample of the DB. A 2 % sample with k=4 gives r_t with correlation 0.97 to the exact value and the same
  recall (B 0.941/0.720/0.722). A 10 % sample with k=20 gives 0.993. At 54M that means one offline pass of all entries against a 0.1–1 % sample (with k
  scaled down) and 2 B per entry. Global centring (subtracting the DB mean vector, 0 B/entry) captures part of the effect (B sf 0.692 at
  λ=0.5 vs 0.715) but is less robust (λ=1 hurts sf on B).
- Cheaper: CSLS with K=500 matches stock K=1000 on family (0.895 vs 0.894), wins on fold (0.238 vs 0.231) and loses 0.013 on sf, at **half
  the Stage-2 cost**. At equal cost it beats stock K=500 by +0.023/+0.033/+0.028. CSLS K=700 is at least as good as stock K=1000 on every metric (B 0.902/0.645/0.245 ; 0.255/0.387/0.438) with 30 % less Stage-2 work.

**(2) Neighbourhood re-ranking** (`idea2_neigh.py`, `idea2b_neigh.py`, logs `idea2_neigh.log`, `idea2b_neigh.log`, `idea2b_on_csls.log`). The DB hit graph
G(n,t) comes from a full all-vs-all run of the stock engine (`runs/all_*`, 11,211 × 1000 hits). Each row is divided by that entry's best hit.
New score = top1(q)·(s/top1(q) + α·Σ_n w_n G(n,t)/Σ w_n) over the query's top-k hits n, with w_n = s(q,n)/top1(q). This uses only DB-internal scores, no labels.
It gives the largest ROC5 gain I found: B **+0.008/+0.025/+0.032** (k=10, α=1, chosen on A). On top of the CSLS shortlist it reaches 0.920/0.684/0.281.
An early version that dropped the per-query scale destroyed sens@FDR (0.03 at 1 %), so keeping the scale matters. It does **not scale**. It needs every DB
entry's hit list (an all-vs-all search over 54M entries) and storage of about 100 neighbours per entry (≈500 B/entry ≈ 1.9 B/res) to keep the gain. Top-50 keeps
sf (0.662) but loses fold. Computing the needed target-vs-target scores on the fly for only the top R=100 candidates (+50 % SW) keeps
about 40 % of the gain. A symmetric/reciprocal score (s(q,t) and s(t,q)) and target-side hubness correction of the final score do nothing or hurt.

**(3) Engine parameters** (`sweep_A.sh`, `engine.py`, `sweep_A.log`, `sweep_B.log`): one at a time on A: cos-scale 45/65, cos-shift −16/−24,
gap-open 16/26, gap-extend 1.6/2.6, aa-weight 0/0.7/2.1, comp-bias-scale 0.5/1.5. Every change is within ±0.003 sf ROC5 of stock (A 0.639), except
cos-scale 45 (−0.020), cos-shift −24 (−0.009) and aa-weight 0 (−0.008). The paper's values are at a flat optimum. The best two on A (aa-weight 2.1: 0.642,
cos-shift −16: 0.642) were checked on B. aa-weight 2.1 gives 0.896/0.641/0.230 ; 0.264/0.390/0.440 and cos-shift −16 gives 0.893/0.640/0.227 ; 0.252/0.364/0.414, against stock 0.894/0.641/0.231 ; 0.255/0.385/0.435. Neither generalises to a ROC5 gain.

**(4) int8 vs fp32 descriptors** (300 B queries, `--prec fp32 --feat-f32 set.feat.bin`): fp32 0.890/0.632/0.252 ; 0.234/0.391/0.451, against
int8 0.890/0.631/0.252 ; 0.233/0.391/0.450. **Quantisation costs nothing**, so there is no headroom there (and fp32 is about 8x slower).
I did not test BLOSUM on/off separately; aa-weight 0 (no BLOSUM term) costs 0.008 sf on A.

## Best defensible combination

**CSLS Stage-1 shortlist (cos − 0.5·r_t, r_t from 200-NN or a DB sample) + per-query calibration score/Lq^0.25.**
On held-out B: **0.912/0.659/0.249 ; 0.301/0.409/0.463**, against stock 0.894/0.641/0.231 ; 0.255/0.385/0.435 on the same queries.
That is +0.018 ROC5 at every level and +0.046/+0.024/+0.028 sens@FDR.
It needs the same compute as stock (Stage 1 does one extra subtraction per target), adds 0 B/res and 2 B/entry, and scales to 54M (r_t from a sample).
It has 3 parameters (k, beta=0.5 standard, g), all chosen on A. For a cheaper operating point, CSLS K=500 + /Lq^0.25 gives
0.895/0.628/0.238 ; 0.293/0.397/0.447 at half the Stage-2 work. CSLS K=700 + /Lq^0.25 gives 0.902/0.645/0.245 ; 0.297/0.403/0.456 (no worse than stock on any metric) at 70 % of the Stage-2 work.

## Not done (time-box)
- The all-queries CSLS finalist (see above).
- No new C++. CSLS should go into Stage 1 natively (one fp16 r_t array).
- No BLOSUM-off-only run, and no diffusion or k-reciprocal variants of the graph method (the graph method
  does not scale anyway).
- No wall-clock timing comparisons. The machine was heavily loaded (load 30–77), so the engine times in the logs are not comparable.

## Files
make_split.py / split_sf.tsv (split), common.py (loader and evaluator), check_eval.py, run_all.py (sub/all stock runs with pre3d dumps),
engine.py (engine on an arbitrary query list), idea1_components.py, idea5_grid.py, idea_learned.py, failures.py, stage1_*.py,
write_csls_cands.py, stock_topk_emul.py, idea2_cosneigh.py, idea2_neigh.py, idea2b_neigh.py, sweep_A.sh, run_csls_all.sh, *.log.
Large run files (runs/*.tsv, *_cache.npz) can be deleted.
