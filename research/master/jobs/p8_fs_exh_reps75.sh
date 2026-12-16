# TIMEOUT: 14400
# Foldseek exhaustive timing repeat at 7.5 M (fs_scale/m_all), 16 threads, load recorded, list discarded.
# load recorded, lists discarded (the scored lists are from the first runs).
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_reps; S=/dev/shm/zerop_master/fs_scale; mkdir -p $O
for x in all:1; do n=${x%:*}; r=${x#*:}; X=$W/scratch/fsr75x; mkdir -p $X; t=fs_exh_${n}_r$r; [ -s $O/$t.time.json ] && continue; rm -rf $X/rp_*
  t0=$(date +%s.%N); $FS search $S/q $S/m_all $X/rp_aln $X/rp_tmp --threads 16 -a --exhaustive-search 1 -e 10 > $O/$t.log 2>&1 || exit 1; t1=$(date +%s.%N)
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"--exhaustive-search 1 -e 10\"}" > $O/$t.time.json; rm -rf $X/rp_*
done
rm -rf $W/scratch/fsr75x
exit 0
