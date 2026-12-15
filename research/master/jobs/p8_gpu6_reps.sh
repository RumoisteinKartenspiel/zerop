# TIMEOUT: 5400
# paper timings on GPU 6 alone: (1) tool (WCCN default, engine v6) fast/default/sensitive, repeats 2 and 3;
# (2) middle stage at 0.5 M (ours, vector top 10k -> SW -> top 1000 -> 3D), 300 TEST queries, own directory so the
# stage times are not reused from lane runs.
export TMPDIR=/dev/shm/zerop_master/tmp; mkdir -p $TMPDIR
P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/reps_gpu6; mkdir -p $O; D=/dev/shm/zerop_master/fe_scope_db_wccn
for r in 2 3; do for m in fast default sensitive; do
  [ -s $O/toolw_${m}_r$r.timing.json ] && continue
  /usr/bin/time -v -o $O/toolw_${m}_r$r.time.txt $P /home/noahh/zerop/scripts/zerop_fe.py search /dev/shm/zerop_master/fs_scope/db $D /dev/shm/zerop_master/runs/toolw_rep.tsv --mode $m --timing-json $O/toolw_${m}_r$r.timing.json.tmp > $O/toolw_${m}_r$r.log 2>&1 || exit 1
  mv $O/toolw_${m}_r$r.timing.json.tmp $O/toolw_${m}_r$r.timing.json
done; done
rm -f /dev/shm/zerop_master/runs/toolw_rep.tsv
cd $W/phase1; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
bash $W/jobs/p8s_build.sh || exit 1
[ -s $O/middle2_test_sum0.5+csls_K10000_gpu6.json ] || MIDDLE_DIR=/dev/shm/zerop_master/p8mid $P middle2.py "dump50k.sum0.5+csls@500000" 10000 /dev/shm/zerop_master/p8s_500000/afdb /dev/shm/zerop_master/p1c/dump.t0@500000_q $O/middle2_test_sum0.5+csls_K10000_gpu6.json || exit 1
cp /dev/shm/zerop_master/p8mid/*timing.json $O/ 2>/dev/null; rm -rf /dev/shm/zerop_master/p8mid
