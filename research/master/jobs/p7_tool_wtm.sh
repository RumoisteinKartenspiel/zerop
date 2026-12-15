# TIMEOUT: 7200
# phase 7: tool with the label-free metric (--metric wccn-tm: WCCN fitted on AFDB TM >= 0.5 pairs only, no SCOPe label),
# SCOPe40 all queries in 3 modes (every query is held out from the metric fit) and held-out CATH K 500/1000/2000 with
# final-z3 in the engine. GPU 6 alone (timed).
export TMPDIR=/dev/shm/zerop_master/tmp; mkdir -p $TMPDIR
P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase7; D=/dev/shm/zerop_master/fe_scope_db_wtm
[ -s $W/phase1/wccn_tm_l0.1.npz ] || exit 1
[ -s $D/build.json ] || $P /home/noahh/zerop/scripts/zerop_fe.py build /dev/shm/zerop_master/fs_scope/db $D --metric wccn-tm || exit 1
for m in fast default sensitive; do
  [ -s $O/toolt_$m.eval.txt ] && continue
  /usr/bin/time -v -o $O/toolt_$m.time.txt $P /home/noahh/zerop/scripts/zerop_fe.py search /dev/shm/zerop_master/fs_scope/db $D /dev/shm/zerop_master/runs/toolt_$m.tsv --mode $m --timing-json $O/toolt_$m.timing.json > $O/toolt_$m.log 2>&1 || exit 1
  for s in all test dev; do echo "$s $($P $W/bin/zeval.py /dev/shm/zerop_master/runs/toolt_$m.tsv $s | head -1)"; done > $O/toolt_$m.eval.txt.tmp && mv $O/toolt_$m.eval.txt.tmp $O/toolt_$m.eval.txt
done
HC=$W/h_cath; RC=/dev/shm/zerop_master/h_cath/runs; OC=$O/cath; mkdir -p $OC; X=/dev/shm/zerop_master/p2; S=/dev/shm/zerop_master/p7wtm_cath
[ -s $S/x.t.f16 ] || $P $W/phase2/make_map_inputs.py cath wtm $S || exit 1
for k in 500 1000 2000; do t=fe6_cath_k${k}_wtm_cs0.5_g35_tmf_fz
  [ -s $OC/$t.timing.json ] || { $W/bin_fe/zerop_fe_gpu_v6 search $HC/queries_q1000.txt $S/cath40 $RC/$t.tsv.tmp --topk $k --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $OC/$t.timing.json.tmp --s1-extra $S/x.t.f16 $S/x.q.f16 --s1-extra-dim 256 --s1-bias $S/rt_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 --final-z3 1.0 --final-z3-vecs $X/cath_s1x_w0.5.t.f16 $X/cath_s1x_w0.5.q.f16 > $OC/$t.log 2>&1 && mv $RC/$t.tsv.tmp $RC/$t.tsv && mv $OC/$t.timing.json.tmp $OC/$t.timing.json; } || exit 1
  for ref in gpu_top1000_r3d_aa14 gpu_dense_r3d_aa14; do
    [ -s $OC/eval_${t}_vs_$ref.json ] || { $P -I $HC/scripts/zeval.py $RC/$t.tsv --json $OC/eval_${t}_vs_$ref.json.tmp --ref $RC/$ref.tsv > $OC/eval_${t}_vs_$ref.log 2>&1 && mv $OC/eval_${t}_vs_$ref.json.tmp $OC/eval_${t}_vs_$ref.json; }
  done
done
