# TIMEOUT: 14400
# NOSTEAL
# H4 / T1 (owner 2026-12-17: 1 B hypotheses, "build a few tests"): pseudo-relevance feedback in vector space
# (PSI-BLAST / Rocchio lesson), zero learned parameters, database side untouched. beta, m chosen on DEV (Stage-1 only),
# then full pipeline (Stage-1 candidates -> engine SW + 3D, same flags as the M2 rows) on SCOPe40 (all 11,211 queries;
# TEST headline with paired CIs vs v2 diag+3D and M2) and CATH S40 (all 30,744 queries; q1000 and unseen panels).
# Control: beta = 0 candidates from the same code (must reproduce M2's engine-internal Stage 1).
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh   # GPU check, nice 19, threads, rec()
mkdir -p /home/noahh/frontier_testbed/zerop_master/e_review/h1b/rec
O=$W/e_review/h1b; X=/dev/shm/zerop_master/h1b; mkdir -p $O $X; cd $W/phase1
E=$W/bin_fe/zerop_fe_gpu_v6; R=/dev/shm/zerop_master/runs; V2D=/dev/shm/zerop_master/v2
[ -s $O/t1_prf_dev.json ] || $P h1b_prf.py dev $O/t1_prf_dev.json > $O/t1_prf_dev.log 2>&1 || { echo "prf dev failed" >> $O/notes.txt; exit 1; }
read B2 M2_ B1 M1_ < <($P -c "
import json; b=json.load(open('$O/t1_prf_dev.json'))['_best_by_dev_sf_plus_fold']
f=lambda k: (k.split('_b')[1].split('_m')[0], k.split('_m')[-1])
print(*f(b['m2']), *f(b['m1']))")
echo "DEV choice: m2 beta=$B2 m=$M2_; m1 beta=$B1 m=$M1_" | tee $O/t1_choice.txt
mk() { [ -s $X/$1.tsv ] || $P h1b_prf.py cands $2 $3 $4 $5 1000 $X/$1.tsv > $O/$1.cands.log 2>&1; }
mk scope_m2_b0 scope m2 0 1; mk scope_m2_prf scope m2 $B2 $M2_; mk scope_m1_prf scope m1 $B1 $M1_
for c in scope_m2_b0 scope_m2_prf scope_m1_prf; do
  $W/jobs/runjob.sh $O h1b_$c $E all --topk 1000 --cands-tsv $X/$c.tsv --gate-thresh 35 --tm-fast1 || echo "run $c failed" >> $O/notes.txt
done
$P $W/bin/headline.py $O/t1_headline fs:$V2D/v2_scope_diag_r3d_r1.tsv:2 fe6_all_k1000_m2_g35_tmf_r1 -- h1b_scope_m2_b0 h1b_scope_m2_prf h1b_scope_m1_prf \
  fe6_all_k1000_m1_g35_tmf_r1 fe6_all_k2000_m2_g35_tmf_r1 fe6_all_k1000_m2w_g35_tmf_r1 > $O/t1_headline.log 2>&1 || echo "headline failed" >> $O/notes.txt
$P v2_upstream_eval.py $O/t1_upstream_scope.json scope v2_gpu_diag_r3d=$V2D/v2_scope_diag_r3d_r1.tsv M2=$R/fe6_all_k1000_m2_g35_tmf_r1.tsv \
  M2_ctrl=$R/h1b_scope_m2_b0.tsv M2_prf=$R/h1b_scope_m2_prf.tsv M1_prf=$R/h1b_scope_m1_prf.tsv M1=$R/fe6_all_k1000_m1_g35_tmf_r1.tsv \
  --ref v2_gpu_diag_r3d --ref M2 > $O/t1_upstream_scope.log 2>&1 || echo "upstream scope eval failed" >> $O/notes.txt
date -u +%FT%TZ > $O/T1_SCOPE_DONE
# CATH S40, all 30,744 queries (no tuning on CATH; DEV choice reused)
HC=$W/h_cath; QA=$HC/data/domains.txt; RC=/dev/shm/zerop_master/h_cath/runs
FL="--topk 1000 --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --gate-thresh 35 --tm-fast1"
mk cath_m2_b0 cath m2 0 1; mk cath_m2_prf cath m2 $B2 $M2_; mk cath_m1_prf cath m1 $B1 $M1_
for c in cath_m2_b0 cath_m2_prf cath_m1_prf; do
  rec h1b_$c $X/$c.out.tsv $E search $QA $HC/data/db/cath40 $X/$c.out.tsv $FL --cands-tsv $X/$c.tsv --timing-json $O/rec/h1b_$c.timing.json
done
$P v2_upstream_eval.py $O/t1_upstream_cath.json cath v2_gpu_diag_r3d=$V2D/v2_cath_all_diag_r3d.tsv M2=$V2D/cath_all_m2.tsv M1=$V2D/cath_all_m1.tsv \
  M2_ctrl=$X/cath_m2_b0.out.tsv M2_prf=$X/cath_m2_prf.out.tsv M1_prf=$X/cath_m1_prf.out.tsv --ref v2_gpu_diag_r3d --ref M2 > $O/t1_upstream_cath.log 2>&1 || echo "upstream cath eval failed" >> $O/notes.txt
for c in cath_m2_b0 cath_m2_prf cath_m1_prf; do
  [ -s $O/zeval_$c.json ] || $P -I $HC/scripts/zeval.py $X/$c.out.tsv --json $O/zeval_$c.json --ref $RC/gpu_top1000_r3d_aa14.tsv --ref $V2D/cath_all_m2.tsv > $O/zeval_$c.log 2>&1
done
$P $W/phase1/h1b_summary.py > $O/h1b_summary.log 2>&1
date -u +%FT%TZ > $O/T1_DONE; exit 0
