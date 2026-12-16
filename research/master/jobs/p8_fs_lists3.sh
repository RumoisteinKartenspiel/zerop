# TIMEOUT: 10800
# Foldseek CPU max-seqs 100000 (-e 10) lists kept at 0.5 M and 5 M for the structure-truth curve (DBs scratch/fsg_*: every
# component subset, correct names), and max-seqs 30000 at 0.5 M. 16 threads; load recorded.
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_scale; S=/dev/shm/zerop_master/fs_scale; F=/dev/shm/zerop_master/fs_fixed
run() { local n=$1 t=$2; shift 2; local X=$W/scratch/fsg_$n; [ -s $F/$t.tsv ] && return 0; rm -rf $X/l3_*
  local t0=$(date +%s.%N); $FS search $S/q $X/m $X/l3_aln $X/l3_tmp --threads 16 -a "$@" > $O/${t}_kept.log 2>&1 || return 1; local t1=$(date +%s.%N)
  $FS convertalis $S/q $X/m $X/l3_aln $X/l3.tsv --format-output query,target,bits,alntmscore --threads 16 >> $O/${t}_kept.log 2>&1 || return 1
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$*\"}" > $O/${t}_kept.time.json
  mv $X/l3.tsv $F/$t.tsv; rm -rf $X/l3_*; }
run 500000 fs_s9.5ms100k_500000 -s 9.5 --max-seqs 100000 -e 10 || exit 1
run 500000 fs_s9.5ms30k_500000 -s 9.5 --max-seqs 30000 -e 10 || exit 1
run 5000000 fs_s9.5ms100k_5000000 -s 9.5 --max-seqs 100000 -e 10 || exit 1
exit 0
