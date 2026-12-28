# Now (2026-12-28): what to do next
1. Done 2026-12-28: E31 (v2, 10,000 candidates), E32 (GPU decode, identical), E33 (stores of 43.5 M entries), E34 (5-bit scan), E38 (domain vectors). Running or queued: E35 (GPU 6, lane zerop), then E39 (quiet times, load < 80;
   writes "machine stayed busy" and no times otherwise); E36 (lane zerop_cpu2) starts by itself after E35. Markers `e_review/nm/e3?/E3?_DONE`, failures `e_review/nm/e3?/notes.txt`.
2. When E35 and E36 are done: times, 5-bit scan at 43.5 M (`e35/scan5`) and accuracy (`e36/eval.json`) into PROGRESS.md, STATUS.md and the paper; always state the 65 % coverage (first part of the archive, not a random sample).
   zerop v2 was not run at that size. Check that `data/afdb50_large/CA_DONE_zerop` exists (E36 creates it after reading the hits; the chunks in RAM must stay until then).
3. Then delete `scratch/af50/{mem,sub*,A,B}` (about 20 GB). The test bed is close to the 500 GB disk rule (478 GB at 21:22 UTC).
4. Paper: E32/E39, E34 and E38 are in STATUS.md but not yet in the paper; only E31 is.

## 05:20 state (borrowed lanes end 06:00; GPU 6 lane still STOPped)
Done since 03:40: tool modes measured at 5 / 7.5 M (sensitive 0.505 P@1000 at 38 ms engine at 7.5 M vs Foldseek-GPU default
0.524 at 98 ms); hold-out B for every engine mode, k-mer union and 3D 10k; protocol-C4 statistics (10,000-replicate fold-
cluster bootstrap) on hold-out B and at 5 / 7.5 M: union beats Foldseek exhaustive significantly at @100 everywhere and at
@1000 on hold-out B (all unions) and at scale for the k-mer union only (GPU-prefilter @1000 CI includes 0 at 5 / 7.5 M);
abstract/STORY say so. Engine v10 (threaded stage-2 gather, -5..-12 % at 5 M) and v11 (threaded 3D gather, no gain:
negative result). Four-GPU timing spread <= 10 %.
Open protocol items: final timings on quiet GPU 6 / 7 (all timings so far on borrowed A40s 0-3; same-day Foldseek CPU
timings on this host); Table 2 head-to-head on CATH at scale; AFDB Clusters 2.0M scale set (we use an AFDB50 sample).
Most valuable next step: overlap gather/upload with kernels across candidate chunks (double buffering) and reuse the
stage-2 pack for 3D (streaming costs ~37 ms/query at 0.5 M forced, ~100 ms at 7.5 M); then the in-tool prefilter hand-off.
When GPU 6 STOP is lifted: rerun p8_e2e_engine + p8_eng_scale3(_75) + Foldseek reps on GPU 6 for the final tables.

## 03:40 state
Done tonight: depth gap closed (union + 3D on top 5k beats Foldseek exhaustive at 0.5 / 5 / 7.5 M; confirmed on hold-out
query set B with CI excluding 0, and label-free); engine v7 (--rescore-topn, middle stage in the engine) and v8
(--bound-scan-max-res, int16 kernel when streaming; identical lists); times measured at every size.
Running: engine set 2 at 5 / 7.5 M (fast, sensitive, union 15k), label-free union at 7.5 M, 7.5 M e2e with prefilter,
Foldseek exhaustive 7.5 M repeat. When done: truth5M_eval (5M, all), curve, make_paper, RESULTS.
Next (most valuable): the host-side gather at scale (half of stage 2 at 5 / 7.5 M): keep the candidate DB in pinned host
RAM / RAM disk or a GPU-resident int8 subset; then an in-tool prefilter hand-off (no TSV/python glue).

## 02:05 state (GPU 6 STOP stays; borrowed x0-x3 until 06:00)
Main result tonight: union of our vectors with Foldseek's prefilter candidates + middle stage + 3D on the top 3-5k beats
Foldseek exhaustive on the method-independent structure truth at 0.5 M (P@1000 0.370 vs 0.360) and 5 M (0.717 vs 0.691)
at ~110 ms/query (engine-measured at 0.5 M, GPU prefilter included) vs 2.7-6.6 s. Running: 7.5 M wide (x2), 7.5 M GPU
union (x1), 5 M wide GPU union (x3), fully measured 5 M e2e (x0), Foldseek-GPU 7.5 M (x3), modes 7.5 M (x2).
When done: truth5M_eval (5 M, all), truth_eval (0.5 M), phase8/curve_two_truths.py, make_paper.sh, RESULTS/STORY numbers.
Next engineering step: move union + candidate hand-off into the tool (python glue is 2/3 of the union wall time).

## 23:40 state (GPU 6 lane paused by STOP: another user on GPUs 4-7; do not remove STOP)
x0: p1t5_chunk8 -> p1u_fsg_union5M_b -> p8_xlane_fsgpu | x1: chunk1 -> chunk2 -> p8_xlane_timing |
x2: p1u_big (k-mer 20k unions, 0.5 M then 5 M; watch work-dir disk, 5 M expansions ~45 GB each) | x3: chunk4 -> p1w_2lvl_middle_b |
cpu: p1t5_eval (waits for 9 chunks; writes truth/two_truths_5M.json) -> p8_zz_cpu16_quiet | cpu2: p8_fs_5Mlists -> p8_fs_5Mlists2.
Then: curve figure on both truths (0.5 M / 5 M), union-budget table, where each method wins -> phase 8 RESULTS + STORY.
Borrowed lanes end 06:00 UTC; unfinished jobs move to the zerop lane (paused).

## 22:50 plan: structure-truth gap at scale (coordinator 22:40), the main open problem
Running/queued: x2 p1u_union05 (union candidates + middle at 0.5 M) -> p1t5_chunk9 -> p1w_wccn_05_curve;
GPU 6 p8_fsgpu (Foldseek-GPU 0.5 M done: default 23 ms/q incl. DB load, sf@1000 0.323; 5 M next) -> p8_fsgpuz_union5M
(Foldseek-GPU/CPU candidates + vector, our middle stage, 5 M and 0.5 M); x0 p2_wtm_fit_eval -> p1w_wtm_middle -> chunks 7-8;
x1 p1w_all_75M -> chunks 1-3; x3 p1w_2lvl_middle -> chunks 4-6; cpu2 fs_curve5M -> fs_curve3 -> p8_fs_5Mlists.
When done: (1) python phase1/truth_eval.py phase1/truth/two_truths.json (0.5 M; picks up union and fsgpu lists in p1f2,
and fs_fixed/fsgpu_*); (2) after all 9 chunks: python phase1/truth5M_eval.py phase1/truth/two_truths_5M.json;
(3) recall-vs-time figure on both truths at 0.5 M and 5 M (0p, ours fast/default/sensitive, ours + union + middle,
Foldseek default/ms10k/exhaustive, Foldseek-GPU), times on GPU 6 / quiet CPU; (4) choose WCCN vs wtm default
using structure truth; (5) write where each method wins into phase 8 RESULTS + STORY.

# NEXT (zerop lead) — what is queued, how to collect it, what to do next

Queues: `/home/noahh/frontier_testbed/queue/qstat`; `zerop` = GPU 6, `zerop_cpu` = CPU. Jobs live in
`queue/<q>/{pending,running,done,failed}`, logs in `queue/<q>/logs/`. Job scripts and the wrapper are in `jobs/`
(`jobs/runjob.sh RECDIR TAG ENGINE QUERIES [run.py args]` skips if `RECDIR/TAG.json` exists, so every job is rerunnable).
Hit TSVs go to `/dev/shm/zerop_master/runs/<TAG>.tsv` (RAM disk; lost on reboot, rerun the job to regenerate).
Engine binaries used by jobs are frozen copies in `bin_fe/` (zerop_fe_gpu_v1: gate; v2: + --s1-bias; zerop_compact_v1: + --vec-out).

## Queued (22:31 UTC by `date`), in run order. Borrowed lanes zerop_x0..x3 = GPUs 0-3 until 2026-12-16 06:00 UTC.
- **zerop** (GPU 6, timings): p8_mid5M_gpu6 (running; 5 M per-stage times) -> p7_cath_tool (CATH, final tool config, sum vs WCCN)
  -> p7_tool_wtm (label-free metric: SCOPe all queries 3 modes + CATH, final-z3 in engine)
- **zerop_x0**: p2_wtm_fit_eval (running) -> p1w_wtm_middle
- **zerop_x1**: p1w_all_75M (running; middle stage at 7.5 M for WCCN / ours / 0p)
- **zerop_x2**: p1g4_truth50k (running) -> p1w_wccn_05_curve
- **zerop_x3**: p1g5_align_fsfix (Foldseek lists with corrected names, aligned) -> p1w_2lvl_middle (64 B codes -> WCCN -> middle, 5 M / 7.5 M)
- **zerop_cpu**: p8_cpu16_quiet (waits for quiet machine) ; **zerop_cpu2**: p8_fs_curve5M (running) -> p8_fs_curve3

When they finish:
1. p1g5 + p1g4 -> `env/bin/python phase1/truth_eval.py phase1/truth/two_truths.json`; replace the provisional
   structure-truth columns (phase1 RESULTS direction 4); add WCCN / wtm middle lists (p1f2 dir) automatically.
2. p2_wtm_fit_eval -> phase4/fe5_all_k*_wtm0.1_*_fzoff.eval.txt (no SCOPe labels: all queries are held out),
   phase1/scale_recall_wtm.json, phase2/cath_runs/eval_fe5_cath_k*_wtm_*.json. If wtm is within ~0.003 of WCCN, make it
   the tool default (reviewer-proof); else keep WCCN with cross-fit numbers.
3. p1w_* -> combined table (phase1 RESULTS "combined pipeline"): per N in {0.5 M, 5 M, 7.5 M}: 0p plain, 0p+middle,
   ours plain, ours+middle, WCCN plain ("vec" variant), WCCN+middle, Foldseek default / max-seqs / exhaustive;
   ms/query per stage (scan from phase 3, SW from middle2 stage2_timing, 3D from r3d timing) and the 54 M extrapolation.
   Recall-vs-time figure: points from middle2_test_*_K{2000,5000,10000,20000}.json + phase8/fs_scale/fs_*.json.
4. p8_cpu16_quiet -> phase8/runs_quiet -> phase8 CPU table (replace shared-machine numbers or add as repeat).

## How to turn outputs into results
- `bash jobs/zeval_runs.sh` (or queue it) adds split evaluations to records; single TSV:
  `env/bin/python bin/zeval.py /dev/shm/zerop_master/runs/<TAG>.tsv test|dev|all`
- Paper CSVs + notebooks: `cd /home/noahh/zerop && bash paper/make_paper.sh`.

## Next things
1. Phase 1 gate from `phase1/scale_recall.json` + `phase1/contam/` + `bin`: `env/bin/python phase1/extrap.py` (54 M extrapolation): recall@1000 at 5M distractors vs stock t0 on plain SCOPe
   (TEST: 0.924/0.773/0.583) at ≤128 B/entry (ITQ-512 + CSLS = 66 B). Write `research/master/phase1/RESULTS.md`.
2. Pick CSLS a/k and gate T on DEV (`bin/zeval_runs.py` records, zeval_dev); write phase 2/3 RESULTS + paper rows.
3. Re-queue `jobs/zeval_runs.sh` on zerop_cpu after GPU jobs; verify codec helper numbers (re-evaluate one TSV).
4. Phase 4 cascade: larger pool (5k-50k) + cheap pass; goal 0.920/0.680/0.245 at stock cost.

## E1–E7 (owner-approved 2026-12-16; review in ../REVIEW_2026-12-16.md)
Queued 12:26 UTC. zerop (GPU 6): e1_m1 (t0+CSLS: SCOPe, CATH, middle 0.5/5/7.5 M + hold-out B) → e2_m2_r3d (sum+CSLS, 3D 3k/5k all sizes + B) → e6_rp (random-projection z3) → e7_extend (M0/M1/M2/M2-WCCN K500-2000 ×3 reps, CATH ×3, M1 3D 5k) → e_aggregate.
foldfusion (GPU 7): e4_fsgpu_einf (Foldseek-GPU -e inf / ms10k -e inf, 0.5/5/7.5 M, 3 reps, gpuserver) → e_aggregate. zerop_cpu2: e4b_rerank_tm (Foldseek-GPU top 10k → TM-align rerank) → e_aggregate.
zerop_cpu: e3_pooled_tm (pooled TM-align truth) → e3_pooled_tm_final (waits for E1/E2/E4b DONE) → e_aggregate.
Outputs: e_review/e*/ (headline_*.md, paired_*.json/txt, eval_*cath*.json, e3/pooled_tm.json); all tables: e_review/TABLES.md
(regenerate any time: env/bin/python phase1/e_aggregate.py). Helpers: phase1/e_paired.py, e_tm.py, e_swn_ids.py, e6_rp_inputs.py.

## Scalability S1–S4 (owner 2026-12-16: scalability is the main axis; billion-structure collections)
Queued on `foldfusion_g6` (GPU 6, idle lane; runs next to the stolen fs_40 job on the same GPU, so S1/S4 wall times are
shared-GPU, records carry load): s3_scan_gpu6 (running 18:03) -> s1_scale_curve -> s2_ivf -> s4_resident -> e_aggregate_scale.
- S1: middle stage at N = 0.5/1/2/5/7.5 M for M2, M2-WCCN, 64 B two-level index; outputs e_review/scale/middle2_*.json (+ .time.txt RSS), s1_paired_*.json.
- S2: IVF (`ivf<nlist>p<nprobe>:sum0.5+csls`, new branch in phase1/scale_recall.py, tested at 20k: full probe = flat) sweep + delta-code sizes -> s2_ivf.json; IVF + middle at 5/7.5 M -> s2_paired_*.json.
- S3: synthetic 64 B code scan 55 M / 220 M / 500 M on device + 1 B streamed from pinned host -> s3_scan.json. GPU 7 shard not run
  (GPU 7 busy with fmv_10 until the deadline); 1 B on two GPUs = one 500 M shard time (identical A40s).
- S4: middle 10k at 5/7.5 M with per-batch GPU-resident candidate DBs (30 queries) and with the store on the RAM disk vs the
  phase-8 streaming reference -> s4_*.json. No in-engine resident store (larger than a few hours).
Collect: `env/bin/python phase1/e_summary.py` (calls phase1/s_summary.py) -> e_review/SUMMARY.md "Scalability" section.
