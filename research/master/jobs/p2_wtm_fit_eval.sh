# TIMEOUT: 14400
# coordinator item (a): WCCN fitted on AFDB structure pairs only (TM >= 0.5, no SCOPe labels; phase1/fit_wtm.py).
# (1) Stage-1 recall at 0 / 0.5 M / 5 M / 7.5 M (TEST), (2) SCOPe40 engine all queries K 500/1000/2000 + final-z3 offline
# (no SCOPe label was used to fit the metric, so "all queries" is held out), (3) held-out CATH K 1000/2000.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
[ -s wccn_tm_l0.1.npz ] || OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 $P fit_wtm.py $W/phase1/wccn_tm_l0.1.npz 0.1 || exit 1
[ -s scale_recall_wtm.json ] && grep -q '"sum0.5-wtm0.1+csls@all"' scale_recall_wtm.json || $P scale_recall.py $W/phase1/scale_recall_wtm.json --csls-ref 20000 --csls-k 5 --budgets 300,1000,2000,5000 --sizes 0,500000,5000000,all --methods sum0.5-wtm0.1+csls || exit 1
S=/dev/shm/zerop_master/p2wtm; R=/dev/shm/zerop_master/runs
[ -s $S/x.t.f16 ] || $P $W/phase2/make_map_inputs.py scope wtm $S || exit 1
for k in 500 1000 2000; do
  t=fe5_all_k${k}_wtm0.1_cs0.5_g35_tmf
  $W/jobs/runjob.sh $W/phase2/runs $t $W/bin_fe/zerop_fe_gpu_v5 all --topk $k --db $S/scope40 --s1-extra $S/x.t.f16 $S/x.q.f16 --s1-extra-dim 256 --s1-bias $S/rt_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 || exit 1
  [ -s $R/${t}_fzoff.tsv ] || $P $W/phase4/fz_offline.py $R/$t.tsv $R/${t}_fzoff.tsv || exit 1
  for x in $t ${t}_fzoff; do [ -s $W/phase4/$x.eval.txt ] || { for s in all test dev; do echo "$s $($P $W/bin/zeval.py $R/$x.tsv $s | head -1)"; done > $W/phase4/$x.eval.txt.tmp && mv $W/phase4/$x.eval.txt.tmp $W/phase4/$x.eval.txt; }; done
done
HC=$W/h_cath; RC=/dev/shm/zerop_master/h_cath/runs; O=$W/phase2/cath_runs; S=/dev/shm/zerop_master/p2wtm_cath
[ -s $S/x.t.f16 ] || $P $W/phase2/make_map_inputs.py cath wtm $S || exit 1
for k in 1000 2000; do t=fe5_cath_k${k}_wtm_cs0.5_g35_tmf
  [ -s $RC/$t.tsv ] || $W/bin_fe/zerop_fe_gpu_v5 search $HC/queries_q1000.txt $S/cath40 $RC/$t.tsv.tmp --topk $k --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $O/$t.timing.json --s1-extra $S/x.t.f16 $S/x.q.f16 --s1-extra-dim 256 --s1-bias $S/rt_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 > $O/$t.log 2>&1 && mv $RC/$t.tsv.tmp $RC/$t.tsv
  [ -s $O/eval_$t.json ] || { $P -I $HC/scripts/zeval.py $RC/$t.tsv --json $O/eval_$t.json.tmp --ref $RC/fe3_cath_k${k}_sx0.5_cs0.5k50_g35_tmf.tsv > $O/eval_$t.eval.log 2>&1 && mv $O/eval_$t.json.tmp $O/eval_$t.json; }
done
