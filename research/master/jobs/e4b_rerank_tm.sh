# TIMEOUT: 43200
# E4b (review 2026-12-16): baseline "Foldseek-GPU candidates -> TM-align rerank" (top 10,000 / 1,000 of the --max-seqs 10000
# -e inf lists from e4_fsgpu_einf.sh, queue foldfusion/GPU 7) at 0.5 / 5 / 7.5 M; 16 CPU threads, nice. Waits up to 8 h
# for each list; rerunnable (TM pairs cached in e_review/tmcache). Then the 0p-TM-truth paired table with the rerank rows.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; O=$W/e_review/e4; mkdir -p $O
for x in 500000:/dev/shm/zerop_master/fs_fixed/fsgpu_ms10keinf_500000.tsv 5000000:$W/scratch/fsg_5000000/fsgpu_ms10keinf_5000000.tsv all:/dev/shm/zerop_master/fs_scale/fs_gpu_ms10keinf_all.tsv; do
  n=${x%%:*}; f=${x#*:}; i=0
  while [ ! -s $f ] && [ $i -lt 960 ]; do sleep 30; i=$((i+1)); done
  [ -s $f ] || { echo "list $f not there after 8 h"; exit 1; }
  [ -s $O/rerank_$n.done ] || { $P e_tm.py rerank $n 16 > $O/rerank_$n.log 2>&1 && date -u +%FT%TZ > $O/rerank_$n.done; } || exit 1
done
$P e_paired.py $O/paired_05A.json 05A 'rr|einf' fsgpu_default_500000,fsgpu_ms10k_500000,fs_exh_500000 > $O/paired_05A.txt 2>&1
$P e_paired.py $O/paired_5M.json 5M 'rr|einf' fsgpu_default_5000000,fsgpu_ms10k_5000000,fs_exhinf_5000000 > $O/paired_5M.txt 2>&1
$P e_paired.py $O/paired_75M.json 75M 'rr|einf' fs_gpu_default_all,fs_gpu_ms10k_all,fs_exhinf_all > $O/paired_75M.txt 2>&1
exit 0
