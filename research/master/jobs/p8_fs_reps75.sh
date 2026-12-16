# TIMEOUT: 10800
# (7.5 M set: DB fs_scale/m_all, work files in scratch/fsr75)
# Foldseek CPU timing repeats (16 threads; spread for the curve; machine shared, load recorded): default, max-seqs 10000 and
# the k-mer prefilter alone, at 0.5 M and 5 M (DBs scratch/fsg_*), 2 repeats. Hit lists are discarded.
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_reps; S=/dev/shm/zerop_master/fs_scale; mkdir -p $O
for n in all; do X=$W/scratch/fsr75; mkdir -p $X
  for r in 1 2; do
    for cfg in default ms10k; do t=fs_${cfg}_${n}_r$r; [ -s $O/$t.time.json ] && continue; rm -rf $X/rp_*
      args=""; [ $cfg = ms10k ] && args="-s 9.5 --max-seqs 10000 -e 10"
      t0=$(date +%s.%N); $FS search $S/q $S/m_all $X/rp_aln $X/rp_tmp --threads 16 -a $args > $O/$t.log 2>&1 || exit 1; t1=$(date +%s.%N)
      echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$args\"}" > $O/$t.time.json; rm -rf $X/rp_*
    done
    t=kmer20k_${n}_r$r; [ -s $O/$t.time.json ] && continue; rm -rf $X/rp_*
    t0=$(date +%s.%N); $FS prefilter $S/q_ss $S/m_all_ss $X/rp_pref --sub-mat 'aa:3di.out,nucl:3di.out' --seed-sub-mat 'aa:3di.out,nucl:3di.out' -s 9.5 -k 0 --target-search-mode 0 --k-score seq:2147483647,prof:2147483647 --alph-size aa:21,nucl:5 --max-seq-len 65535 --max-seqs 20000 --split 0 --split-mode 2 --split-memory-limit 0 -c 0 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --diag-score 1 --exact-kmer-matching 0 --mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 --min-ungapped-score 30 --add-self-matches 0 --spaced-kmer-mode 1 --db-load-mode 0 --pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 --threads 16 > $O/$t.log 2>&1 || exit 1
    t1=$(date +%s.%N); echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\"}" > $O/$t.time.json; rm -rf $X/rp_*
  done
done
rm -rf $X
exit 0
