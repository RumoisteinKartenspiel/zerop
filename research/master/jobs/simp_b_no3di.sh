# TIMEOUT: 10800
# NOSTEAL
# Architecture simplification, test B (owner 2026-12-17, "Queue both tests"): M2 without 3Di. 3Di is Foldseek's learned
# encoder (possibly trained on SCOPe); here the 3-mer vector uses residue states from 0p's own 55-D descriptors only
# (phase1/simp_b_inputs.py): B1 'hp' = random hyperplanes (seed 0) through 0p's dequantisation origin, smoothed by the
# parameter-free SimHash kernel (zero fitted parameters); B2 'km' = k-means states fitted on DEV residues (no labels,
# FITTED). Bit count chosen on DEV only (Stage-1 vector ROC5). Everything else exactly M2-RP-c (E6 'rpc'): seeded
# projection to 256-D, int8 clip 0.25, w = 0.5, CSLS a = 0.5 k = 50, engine v6, K1000, gate 35, tm-fast1.
# Rows: SCOPe40 all queries (TEST headline with paired CIs vs M2, M1, v2 diag+3D; upstream panels) and CATH S40 all
# 30,744 queries (q1000 H/T and unseen panels). GPU (one lane), nice 19.
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
O=$W/e_review/simp; S=/dev/shm/zerop_master/simp/b; mkdir -p $O/rec $S
E=$W/bin_fe/zerop_fe_gpu_v6; R=/dev/shm/zerop_master/runs
bash $W/jobs/p2_inputs.sh || exit 1
[ -s $S/dev_select.json ] && grep -q '"choice"' $S/dev_select.json && ls $S/cath_*_rt.f32 > /dev/null 2>&1 || \
  { cd $W/phase1 && $P simp_b_inputs.py $S --bits 4,5,6,7 --arms hp,km > $O/b_inputs.log 2>&1 || { echo "b inputs failed" >> $O/notes.txt; exit 1; }; }
cp $S/dev_select.json $O/b_dev_select.json
ARMS=$($P -c "import json;c=json.load(open('$S/dev_select.json'))['choice'];print(' '.join(f'{a}{b}' for a,b in c.items()))")
TAGS=""
for v in $ARMS; do t=fe6_all_k1000_sx0.5$v"nd3di"_cs0.5k50_g35_tmf; TAGS="$TAGS $t"
  $W/jobs/runjob.sh $O/rec $t $E all --topk 1000 --s1-extra $S/scope_$v.t.f16 $S/scope_$v.q.f16 --s1-bias $S/scope_${v}_rt.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 || exit 1
done
$P $W/bin/headline.py $O/headline_B fe6_all_k1000_m2_g35_tmf_r1 fe6_all_k1000_m1_g35_tmf_r1 fs:$D/v2_scope_diag_r3d_r1.tsv:2 -- $TAGS fe6_all_k1000_sx0.5rpc_cs0.5k50_g35_tmf > $O/headline_B.log 2>&1 || echo "headline B failed" >> $O/notes.txt
FL="--topk 1000 --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d"
QA=$HC/data/domains.txt; CU=""
for v in $ARMS; do t=cath_all_b_$v
  rec $t $D/$t.tsv $E search $QA $HC/data/db/cath40 $D/$t.tsv $FL --timing-json $O/rec/$t.timing.json --s1-extra $S/cath_$v.t.f16 $S/cath_$v.q.f16 --s1-bias $S/cath_${v}_rt.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1
  CU="$CU B_$v=$D/$t.tsv"
done
SU=""; for t in $TAGS; do SU="$SU B_${t#fe6_all_k1000_sx0.5}=$R/$t.tsv"; done
$P $W/phase1/v2_upstream_eval.py $O/upstream_B_scope.json scope M2=$R/fe6_all_k1000_m2_g35_tmf_r1.tsv M1=$R/fe6_all_k1000_m1_g35_tmf_r1.tsv \
  v2_gpu_diag_r3d=$D/v2_scope_diag_r3d_r1.tsv M2_rpc3di=$R/fe6_all_k1000_sx0.5rpc_cs0.5k50_g35_tmf.tsv $SU --ref M2 --ref v2_gpu_diag_r3d > $O/upstream_B_scope.log 2>&1 || echo "upstream B scope failed" >> $O/notes.txt
$P $W/phase1/v2_upstream_eval.py $O/upstream_B_cath.json cath M2=$D/cath_all_m2.tsv M1=$D/cath_all_m1.tsv v2_gpu_diag_r3d=$D/v2_cath_all_diag_r3d.tsv $CU \
  --ref M2 --ref v2_gpu_diag_r3d > $O/upstream_B_cath.log 2>&1 || echo "upstream B cath failed" >> $O/notes.txt
ls -l $S/*.q.f16 $S/*.code64.u8 > $O/b_files.txt
$P $W/phase1/simp_summary.py > $O/simp_summary.log 2>&1
date -u +%FT%TZ > $O/B_DONE; exit 0
