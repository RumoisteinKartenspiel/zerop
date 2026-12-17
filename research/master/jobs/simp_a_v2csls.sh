# TIMEOUT: 10800
# Architecture simplification, test A (owner 2026-12-17, "Queue both tests"): does M1's parameter-free hubness
# correction (CSLS, a = 0.5, k = 50, fixed, not tuned) also lift zerop v2 (upstream b369db8)?
#  A1  v2 CPU engine (sw_fast_0p_mmap, v2 defaults: int8, top-1000, max-out 1000, cos-shift -20, aa 1.4, --rev
#      --comp-bias, --rescore3d = MIT sw*sqrt(TM_ms*lrLDDT)) fed with Stage-1 lists from v2's own tier0 vectors via
#      --cands-tsv: control (plain cosine top-1000 = v2's default Stage 1; checked equal to v2 CPU default on 20
#      queries: 19,998 / 20,000 pairs, identical scores) vs CSLS-corrected top-1000.
#  A2  v2 GPU diag + 3D with score' = score - 0.5 * r_t, r_t = mean top-50 v2 diag+3D scores of the target's own
#      search (from the existing all-vs-all run).
#  A3  union of the v2 diag shortlist and the A1 CSLS shortlist (<= 2,000 per query), rescored by v2's CPU SW + 3D.
# SCOPe40 (all 11,211 as queries; TEST headline + upstream panels) and CATH S40 (all 30,744; q1000 + unseen panels).
# CPU only (no GPU), nice 19, threads min(50, free cores).
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
O=$W/e_review/simp; S=/dev/shm/zerop_master/simp; mkdir -p $O/rec $S; V2_OUT=$O
M=$V2/bin/sw_fast_0p_mmap
FL="--topk 1000 --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --threads $TH"
FU="--topk 2000 --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --threads $TH"
# rec() from v2_lib writes to $O/rec (O re-pointed above)
for db in scope40 cath40; do
  for s in aa ca feat_u8 meta rscale_f32 tier0_fp16; do ln -sf $D/$db.$s $S/q_$db.$s; done   # query prefix != target prefix
  for a in 0 0.5; do t=${db}_a$a
    [ -s $S/cands_$t.tsv ] || /usr/bin/time -v -o $O/rec/cands_$t.time $P $W/phase1/simp_cands.py $D/$db $S/cands_$t.tsv 1000 $a 50 > $O/cands_$t.log 2>&1 || { echo "cands $t failed" >> $O/notes.txt; exit 1; }
  done
done
# A1
for db in scope40 cath40; do for a in 0 0.5; do t=a1_${db}_a$a
  rec $t $S/$t.tsv $M search $S/q_$db $D/$db $S/$t.tsv --cands-tsv $S/cands_${db}_a$a.tsv $FL --timing-json $O/rec/$t.timing.json
done; done
# A2
DS=$D/v2_scope_diag_r3d_r1.tsv; DC=$D/v2_cath_all_diag_r3d.tsv
[ -s $S/a2_scope40.tsv ] || $P $W/phase1/simp_hub.py $DS $S/a2_scope40.tsv 0.5 50 > $O/a2_scope40.log 2>&1
[ -s $S/a2_cath40.tsv ] || $P $W/phase1/simp_hub.py $DC $S/a2_cath40.tsv 0.5 50 > $O/a2_cath40.log 2>&1
# A3: union lists (diag shortlist first, then CSLS list; duplicates dropped)
for db in scope40 cath40; do src=$DS; [ $db = cath40 ] && src=$DC
  [ -s $S/cands_u_$db.tsv ] || { cut -f1,2 $src | cat - $S/cands_${db}_a0.5.tsv | awk -F'\t' '!seen[$1"\t"$2]++' | sort -s -t$'\t' -k1,1 > $S/cands_u_$db.tsv.tmp && mv $S/cands_u_$db.tsv.tmp $S/cands_u_$db.tsv; }
  rec a3_$db $S/a3_$db.tsv $M search $S/q_$db $D/$db $S/a3_$db.tsv --cands-tsv $S/cands_u_$db.tsv $FU --timing-json $O/rec/a3_$db.timing.json
done
# ---------------- evaluation ----------------
R=/dev/shm/zerop_master/runs
$P $W/bin/headline.py $O/headline_A fs:$D/v2_scope_diag_r3d_r1.tsv:2 fs:$D/v2_scope_cpu_r1.tsv:2 -- fs:$S/a1_scope40_a0.tsv:2 fs:$S/a1_scope40_a0.5.tsv:2 \
  fs:$S/a2_scope40.tsv:2 fs:$S/a3_scope40.tsv:2 fe6_all_k1000_m1_g35_tmf_r1 fe6_all_k1000_m2_g35_tmf_r1 > $O/headline_A.log 2>&1 || echo "headline A failed" >> $O/notes.txt
$P $W/phase1/v2_upstream_eval.py $O/upstream_A_scope.json scope v2_gpu_diag_r3d=$DS v2_cpu=$D/v2_scope_cpu_r1.tsv A1_ctrl=$S/a1_scope40_a0.tsv \
  A1_csls=$S/a1_scope40_a0.5.tsv A2_hub=$S/a2_scope40.tsv A3_union=$S/a3_scope40.tsv M1=$R/fe6_all_k1000_m1_g35_tmf_r1.tsv \
  --ref v2_gpu_diag_r3d --ref v2_cpu > $O/upstream_A_scope.log 2>&1 || echo "upstream A scope failed" >> $O/notes.txt
$P $W/phase1/v2_upstream_eval.py $O/upstream_A_cath.json cath v2_gpu_diag_r3d=$DC v2_cpu=$D/v2_cath_all_cpu.tsv A1_ctrl=$S/a1_cath40_a0.tsv \
  A1_csls=$S/a1_cath40_a0.5.tsv A2_hub=$S/a2_cath40.tsv A3_union=$S/a3_cath40.tsv M1=$D/cath_all_m1.tsv \
  --ref v2_gpu_diag_r3d --ref v2_cpu > $O/upstream_A_cath.log 2>&1 || echo "upstream A cath failed" >> $O/notes.txt
$P $W/phase1/simp_summary.py > $O/simp_summary.log 2>&1
date -u +%FT%TZ > $O/A_DONE; exit 0
