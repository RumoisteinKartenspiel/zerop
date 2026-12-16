# TIMEOUT: 7200
# FINAL timing on GPU 6 (lane zerop) of the union's first pass: Foldseek-GPU ungapped prefilter, max-seqs 20000 (same
# arguments as p1u_gpupref), 300 TEST queries, at 0.5 M, 5 M and 7.5 M, 3 repeats each, timing only (lists exist).
export TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; O=$W/phase8/fs_gpu_gpu6; mkdir -p $O
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpref_gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpref_gpu.csv
G75=$W/scratch/fsg_gp75
if [ ! -s $G75/mpad.done ]; then rm -rf $G75; mkdir -p $G75; $FG makepaddedseqdb $S/m_all $G75/mpad --threads 16 > $G75/prep.log 2>&1 || exit 1; echo ok > $G75/mpad.done; fi
for n in 500000 5000000 all; do X=$W/scratch/fsg_$n; [ $n = all ] && X=$G75
  for r in 1 2 3; do t=gpref20k_${n}_r$r; [ -s $O/$t.time.json ] && continue; rm -rf $X/gp_g6*
    t0=$(date +%s.%N)
    $FG ungappedprefilter $S/q_ss $X/mpad_ss $X/gp_g6 --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 > $O/$t.log 2>&1 || exit 1
    t1=$(date +%s.%N); echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\"}" > $O/$t.time.json
    rm -rf $X/gp_g6*
  done
done
rm -rf $G75
exit 0
