# TIMEOUT: 10800
# (FINAL timings on GPU 6, lane zerop: timing only, lists from the borrowed-lane run are kept; output phase8/fs_gpu_gpu6)
# Foldseek-GPU at 7.5 M (all entries; padded DB built on disk from fs_scale/m_all, removed afterwards): default and
# --max-seqs 10000 -e 10, timed (2 repeats), lists kept for the 7.5 M two-truths table. GPU of this lane, 16 threads.
export TMPDIR=/dev/shm/zerop_master/tmp
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master
S=/dev/shm/zerop_master/fs_scale; O=$W/phase8/fs_gpu_gpu6; G=$W/scratch/fsg75g6; mkdir -p $G $O
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/fsg75_gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/fsg75_gpu.csv
if [ ! -s $G/mpad.done ]; then rm -rf $G/mpad*; $FG makepaddedseqdb $S/m_all $G/mpad --threads 16 > $G/prep.log 2>&1 || exit 1; echo ok > $G/mpad.done; fi
for r in 1 2; do for cfg in default ms10k; do t=fsgpu_${cfg}_all_r$r; [ -s $O/$t.time.json ] && continue
  args=""; [ $cfg = ms10k ] && args="--max-seqs 10000 -e 10"; rm -rf $G/x_*
  t0=$(date +%s.%N); $FG search $S/q $G/mpad $G/x_aln $G/x_tmp --gpu 1 --threads 16 -a $args > $O/$t.log 2>&1 || exit 1; t1=$(date +%s.%N)
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"--gpu 1 $args\", \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\"}" > $O/$t.time.json
  if false; then $FG convertalis $S/q $G/mpad $G/x_aln $S/fsgpu_${cfg}_all.tsv.tmp --format-output query,target,bits,alntmscore --threads 16 >> $O/$t.log 2>&1 && mv $S/fsgpu_${cfg}_all.tsv.tmp $S/fs_gpu_${cfg}_all.tsv || exit 1; fi
  rm -rf $G/x_*
done; done
rm -rf $G
exit 0
