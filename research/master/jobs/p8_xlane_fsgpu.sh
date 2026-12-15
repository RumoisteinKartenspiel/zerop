# TIMEOUT: 7200
# Foldseek-GPU repeat timings on a borrowed A40 (GPU UUID recorded), 0.5 M and 5 M, default and max-seqs 10000, 2 repeats,
# 16 threads; padded DBs from scratch/fsg_* (built by p8_fsgpu). SCOPe recall is not re-evaluated (identical lists).
export TMPDIR=/dev/shm/zerop_master/tmp
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_gpu_xlane; S=/dev/shm/zerop_master/fs_scale; mkdir -p $O
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > $O/gpu_start.csv
for n in 500000 5000000; do X=$W/scratch/fsg_$n; [ -s $X/mpad.done ] || { echo "no padded DB $n"; exit 1; }
  for r in 1 2; do for cfg in default ms10k; do t=fsgpu_${cfg}_${n}_r$r; [ -s $O/$t.time.json ] && continue
    args=""; [ $cfg = ms10k ] && args="--max-seqs 10000 -e 10"; rm -rf $X/x_$t*
    t0=$(date +%s.%N); $FG search $S/q $X/mpad $X/x_${t}_aln $X/x_${t}_tmp --gpu 1 --threads 16 -a $args > $O/$t.log 2>&1 || exit 1; t1=$(date +%s.%N)
    echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"--gpu 1 $args\", \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\"}" > $O/$t.time.json
    rm -rf $X/x_$t*
  done; done
done
exit 0
