# TIMEOUT: 10800
# E6 (review 2026-12-16): M2 with a random-projection z3 (no fitted basis; phase1/e6_rp_inputs.py, variants rp / rpc)
# vs the SVD z3 (M2), engine v6, K1000 gate 35 tm-fast1, CSLS a 0.5 k 50: SCOPe40 all queries (TEST headline with CIs)
# and CATH q1000 (topology bootstrap). Scale not run (cheap check first).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; E=$W/bin_fe/zerop_fe_gpu_v6; O=$W/e_review/e6; S=/dev/shm/zerop_master/e6; mkdir -p $O $S
bash $W/jobs/p2_inputs.sh || exit 1
[ -s $S/cath_rpc_rt.f32 ] || $P e6_rp_inputs.py $S > $O/inputs.log 2>&1 || exit 1
TAGS=""
for v in svd rp rpc; do t=fe6_all_k1000_sx0.5${v}_cs0.5k50_g35_tmf; TAGS="$TAGS $t"
  if [ $v = svd ]; then X="--s1-extra /dev/shm/zerop_master/p2/s1x_w0.5.t.f16 /dev/shm/zerop_master/p2/s1x_w0.5.q.f16 --s1-bias /dev/shm/zerop_master/p2/rt_w0.5_k50.f32"
  else X="--s1-extra $S/scope_$v.t.f16 $S/scope_$v.q.f16 --s1-bias $S/scope_${v}_rt.f32"; fi
  $W/jobs/runjob.sh $O $t $E all --topk 1000 $X --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 || exit 1
done
FSS=/dev/shm/zerop_master/fs_scope
[ -s $O/headline_e6.json ] || $P $W/bin/headline.py $O/headline_e6 fe6_all_k1000_sx0.5svd_cs0.5k50_g35_tmf up_gpu_all_k1000_r3d1_aa1.4_1 fs:$FSS/fsgpu_default_scope.tsv:2 -- $TAGS > $O/headline_e6.log 2>&1 || echo "headline failed" >> $O/notes.txt
HC=$W/h_cath; RC=/dev/shm/zerop_master/h_cath/runs
for v in rp rpc; do t=fe6_cath_k1000_sx0.5${v}_cs0.5_g35_tmf
  [ -s $RC/$t.tsv ] || { $E search $HC/queries_q1000.txt $HC/data/db/cath40 $RC/$t.tsv.tmp --topk 1000 --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $O/$t.timing.json --s1-extra $S/cath_$v.t.f16 $S/cath_$v.q.f16 --s1-bias $S/cath_${v}_rt.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 > $O/$t.log 2>&1 && mv $RC/$t.tsv.tmp $RC/$t.tsv; } || exit 1
  [ -s $O/eval_$t.json ] || $P -I $HC/scripts/zeval.py $RC/$t.tsv --json $O/eval_$t.json --ref $RC/fe3_cath_k1000_sx0.5_cs0.5k50_g35_tmf.tsv --ref $RC/gpu_top1000_r3d_aa14.tsv --ref $RC/fsgpu_default_cath.tsv > $O/eval_$t.log 2>&1 || echo "cath eval $t failed" >> $O/notes.txt
done
date -u +%FT%TZ > $O/DONE; exit 0
