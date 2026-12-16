# TIMEOUT: 10800
# (set 3: -s 4 and -s 9.5 --max-seqs 100000 -e 10, the remaining curve points)
# Foldseek CPU timing repeats (16 threads; spread for the curve; machine shared, load recorded): default, max-seqs 10000 and
# the k-mer prefilter alone, at 0.5 M and 5 M (DBs scratch/fsg_*), 2 repeats. Hit lists are discarded.
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_reps; S=/dev/shm/zerop_master/fs_scale; mkdir -p $O
for n in 500000 5000000; do X=$W/scratch/fsg_$n
  for r in 1; do
    for cfg in s4 ms100k; do t=fs_${cfg}_${n}_r$r; [ -s $O/$t.time.json ] && continue; rm -rf $X/rp_*
      args="-s 4"; [ $cfg = ms100k ] && args="-s 9.5 --max-seqs 100000 -e 10"
      t0=$(date +%s.%N); $FS search $S/q $X/m $X/rp_aln $X/rp_tmp --threads 16 -a $args > $O/$t.log 2>&1 || exit 1; t1=$(date +%s.%N)
      echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$args\"}" > $O/$t.time.json; rm -rf $X/rp_*
    done
  done
done
exit 0
