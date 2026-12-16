# TIMEOUT: 7200
# Paper timing repeats on a borrowed A40 (GPU 6 occupied by another user): SCOPe40 tool fast / sensitive (WCCN, engine v6)
# x3, and held-out CATH final configuration (WCCN, final-z3) K500 / 1000 / 2000 x2. GPU UUID and load recorded. Hit lists
# are not re-evaluated (deterministic; accuracy from p7 runs).
export TMPDIR=/dev/shm/zerop_master/tmp; mkdir -p $TMPDIR
P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/reps_xlane; mkdir -p $O
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > $O/gpu2_$(date +%H%M).csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu2_$(date +%H%M).csv
for r in 1 2 3; do for m in fast sensitive; do t=tool_wccn_${m}_r$r; [ -s $O/$t.timing.json ] && continue
  $P /home/noahh/zerop/scripts/zerop_fe.py search /dev/shm/zerop_master/fs_scope/db /dev/shm/zerop_master/fe_scope_db_wccn /dev/shm/zerop_master/runs/toolx2.tsv --mode $m --timing-json $O/$t.timing.json.tmp > $O/$t.log 2>&1 || exit 1
  cut -d' ' -f1-3 /proc/loadavg > $O/$t.load; mv $O/$t.timing.json.tmp $O/$t.timing.json
done; done
HC=$W/h_cath; X=/dev/shm/zerop_master/p2; E=$W/bin_fe/zerop_fe_gpu_v6; S=/dev/shm/zerop_master/p2w_cath
for r in 1 2; do for k in 500 1000 2000; do t=cath_wccn_k${k}_r$r; [ -s $O/$t.timing.json ] && continue
  $E search $HC/queries_q1000.txt $S/cath40 /dev/shm/zerop_master/runs/cathx.tsv --topk $k --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $O/$t.timing.json.tmp --s1-extra $S/x.t.f16 $S/x.q.f16 --s1-extra-dim 256 --s1-bias $S/rt_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 --final-z3 1.0 --final-z3-vecs $X/cath_s1x_w0.5.t.f16 $X/cath_s1x_w0.5.q.f16 > $O/$t.log 2>&1 || exit 1
  cut -d' ' -f1-3 /proc/loadavg > $O/$t.load; mv $O/$t.timing.json.tmp $O/$t.timing.json
done; done
rm -f /dev/shm/zerop_master/runs/toolx2.tsv /dev/shm/zerop_master/runs/cathx.tsv
exit 0
