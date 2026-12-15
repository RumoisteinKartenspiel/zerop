# TIMEOUT: 7200
# Paper timings on a borrowed A40 (GPU 6 is occupied by another user since ~23:30): records which GPU (UUID, name) and the
# load. (1) tool default (WCCN, engine v6), 3 repeats, as a cross-check against the GPU-6 numbers (4.08 ms);
# (2) label-free tool default; (3) middle stage at 0.5 M with a 20k candidate budget (WCCN vector top 20k -> SW -> top
# 1000 -> 3D), the stage cost of the 20k union pipelines.
export TMPDIR=/dev/shm/zerop_master/tmp; mkdir -p $TMPDIR
P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/reps_xlane; mkdir -p $O
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > $O/gpu_$(date +%H%M).csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu_$(date +%H%M).csv
for r in 1 2 3; do for x in wccn:fe_scope_db_wccn wtm:fe_scope_db_wtm; do mt=${x%%:*}; D=/dev/shm/zerop_master/${x#*:}
  [ $mt = wtm ] && [ $r -gt 1 ] && continue; t=tool_${mt}_default_r$r; [ -s $O/$t.timing.json ] && continue
  $P /home/noahh/zerop/scripts/zerop_fe.py search /dev/shm/zerop_master/fs_scope/db $D /dev/shm/zerop_master/runs/toolx_rep.tsv --mode default --timing-json $O/$t.timing.json.tmp > $O/$t.log 2>&1 || exit 1
  echo "$(cut -d' ' -f1-3 /proc/loadavg)" > $O/$t.load; mv $O/$t.timing.json.tmp $O/$t.timing.json
done; done
rm -f /dev/shm/zerop_master/runs/toolx_rep.tsv
cd $W/phase1; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
bash $W/jobs/p8s_build.sh || exit 1
[ -s $O/middle2_test_wccn_K20000_xlane.json ] || MIDDLE_DIR=/dev/shm/zerop_master/p8midx $P middle2.py "dump50k.sum0.5-wccn0.1+csls@500000" 20000 /dev/shm/zerop_master/p8s_500000/afdb /dev/shm/zerop_master/p1c/dump.t0@500000_q $O/middle2_test_wccn_K20000_xlane.json || exit 1
cp /dev/shm/zerop_master/p8midx/*timing.json $O/ 2>/dev/null; rm -rf /dev/shm/zerop_master/p8midx
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > $O/gpu_end.csv
