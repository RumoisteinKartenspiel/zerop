# TIMEOUT: 36000
# quiet-machine repeat of the CPU-16 timings (phase 8): waits until none of our GPU lanes and the other CPU lane run a job
# (GPU 6 lane included) and the 1-min load is below 24 of 192 cores, then marks TIMED_CPU
# (our other jobs wait) and runs 0p stock K1000 / K500 and ours K500 / 1000 / 2000, 2 repeats each. Load logged.
Q=/home/noahh/frontier_testbed/queue; W=/home/noahh/frontier_testbed/zerop_master; R=$W/phase8/runs_quiet; mkdir -p $R
busy() { ls $Q/zerop_x0/running $Q/zerop_x1/running $Q/zerop_x2/running $Q/zerop_x3/running $Q/zerop_cpu2/running $Q/zerop/running 2>/dev/null | grep -q '\.sh'; }
while busy || [ "$(awk '{print ($1 < 24)}' /proc/loadavg)" != 1 ]; do sleep 60; done
touch /dev/shm/zerop_master/TIMED_CPU; L=$R/machine_load.txt; (while true; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(nproc)" >> $L; sleep 30; done) & LP=$!; trap 'kill $LP; rm -f /dev/shm/zerop_master/TIMED_CPU' EXIT
bash $W/jobs/p2_inputs.sh; X=/dev/shm/zerop_master/p2; E=$W/upstream/bin/sw_fast_0p_mmap
for i in 1 2; do
  $W/jobs/runjob.sh $R up_cpu16_all_k1000_r3d1_aa1.4_$i $E all --cpu-threads 16 --topk 1000 --maxout 1000 || exit 1
  $W/jobs/runjob.sh $R up_cpu16_all_k500_r3d1_tmf_aa1.4_$i $E all --cpu-threads 16 --topk 500 --maxout 500 --tm-fast1 || exit 1
  for k in 500 1000 2000; do
    $W/jobs/runjob.sh $R cpu16_ours_k${k}_sxcs_g35_tmf_$i $E all --cpu-threads 16 --topk $k --maxout $(( k<1000 ? k : 1000 )) --cands-tsv $X/cands_sxcs_k$k.tsv --gate-enable --gate-thresh 35 --skip-rev-early --tm-fast1 || exit 1
  done
done
( cd $W/phase2 && /usr/bin/time -f "%e s wall, %U s user (make_cands K=1000, 16 threads, incl. I/O)" -o $R/stage1_cpu_time.txt env OMP_NUM_THREADS=16 /home/noahh/frontier_testbed/env/bin/python make_cands.py /dev/shm/zerop_master/p2/tmp_cands_q.tsv 1000 0.5 0.5 50 )
