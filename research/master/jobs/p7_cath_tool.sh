# TIMEOUT: 5400
# phase 7 on held-out CATH S40 (1,000 queries): the tool's final configuration in the engine (v6, final-z3 1.0 on the
# original z3 vectors), Stage 1 = summed vector (sum) or DEV-fitted WCCN (wccn); K 500/1000/2000; GPU 6 alone (timed).
# Evaluation with paired topology bootstrap vs 0p default (gpu_top1000_r3d_aa14) and 0p exhaustive (gpu_dense_r3d_aa14).
HC=/home/noahh/frontier_testbed/zerop_master/h_cath; RC=/dev/shm/zerop_master/h_cath/runs; O=/home/noahh/frontier_testbed/zerop_master/phase7/cath; mkdir -p $O
P=/home/noahh/frontier_testbed/env/bin/python; E=/home/noahh/frontier_testbed/zerop_master/bin_fe/zerop_fe_gpu_v6; X=/dev/shm/zerop_master/p2
FZ="--final-z3 1.0 --final-z3-vecs $X/cath_s1x_w0.5.t.f16 $X/cath_s1x_w0.5.q.f16"
for k in 500 1000 2000; do for m in sum wccn; do
  t=fe6_cath_k${k}_${m}_cs0.5_g35_tmf_fz
  if [ $m = sum ]; then DB=$HC/data/db/cath40; S1="--s1-extra $X/cath_s1x_w0.5.t.f16 $X/cath_s1x_w0.5.q.f16 --s1-bias $X/cath_rt_w0.5_k50.f32"
  else DB=/dev/shm/zerop_master/p2w_cath/cath40; S=/dev/shm/zerop_master/p2w_cath; S1="--s1-extra $S/x.t.f16 $S/x.q.f16 --s1-extra-dim 256 --s1-bias $S/rt_k50.f32"; fi
  [ -s $O/$t.timing.json ] || { $E search $HC/queries_q1000.txt $DB $RC/$t.tsv.tmp --topk $k --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $O/$t.timing.json.tmp $S1 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 $FZ > $O/$t.log 2>&1 && mv $RC/$t.tsv.tmp $RC/$t.tsv && mv $O/$t.timing.json.tmp $O/$t.timing.json; } || exit 1
  for ref in gpu_top1000_r3d_aa14 gpu_dense_r3d_aa14; do
    [ -s $O/eval_${t}_vs_$ref.json ] || { $P -I $HC/scripts/zeval.py $RC/$t.tsv --json $O/eval_${t}_vs_$ref.json.tmp --ref $RC/$ref.tsv > $O/eval_${t}_vs_$ref.log 2>&1 && mv $O/eval_${t}_vs_$ref.json.tmp $O/eval_${t}_vs_$ref.json; }
  done
done; done
