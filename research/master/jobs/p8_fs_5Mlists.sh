# TIMEOUT: 14400
# Foldseek CPU lists at 5 M kept for the 5 M structure truth (p8_fs_curve5M deletes its hit lists after the SCOPe-label
# evaluation): max-seqs 10000 and exhaustive, 16 threads. DB built with every component subset (no header bug).
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; P=/home/noahh/frontier_testbed/env/bin/python; A=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50; Q=/dev/shm/zerop_master/fs_scope/db
W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_scale; S=/dev/shm/zerop_master/fs_scale; X=$W/scratch/fs5Ml; F=/dev/shm/zerop_master/fs_fixed; n=5000000
mkdir -p $F; sub=$X/a; M=$X/m
if [ ! -s $X/done ]; then rm -rf $X; mkdir -p $X
  $FS createsubdb $S/afdb_$n.keys $A $sub --subdb-mode 1 >> $X/prep.log 2>&1 || exit 1
  for e in _ss _ca _h; do rm -f $sub$e $sub$e.index $sub$e.dbtype; $FS createsubdb $S/afdb_$n.keys $A$e $sub$e --subdb-mode 1 >> $X/prep.log 2>&1 || exit 1; done
  for e in "" _ss _ca _h; do c=$(wc -l < $sub$e.index); [ $c -eq $n ] || { echo "subset $e has $c"; exit 1; }; done
  for e in "" _ss _ca _h; do $FS concatdbs $Q$e $sub$e $M$e --threads 16 >> $X/prep.log 2>&1 || exit 1; done
  rm -f $sub $sub.* ${sub}_*; echo ok > $X/done
fi
run() { local t=$1; shift; [ -s $F/$t.tsv ] && return 0
  local t0=$(date +%s.%N); $FS search $S/q $M $X/aln_$t $X/tmp_$t --threads 16 -a "$@" > $O/${t}_kept.log 2>&1 || return 1; local t1=$(date +%s.%N)
  $FS convertalis $S/q $M $X/aln_$t $X/$t.tsv --format-output query,target,bits,alntmscore --threads 16 >> $O/${t}_kept.log 2>&1 || return 1
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$*\"}" > $O/${t}_kept.time.json
  $P $W/phase8/fs_scale_eval.py $X/$t.tsv $S/queries.names $O/${t}_kept.json || return 1
  mv $X/$t.tsv $F/$t.tsv.tmp && mv $F/$t.tsv.tmp $F/$t.tsv; rm -rf $X/tmp_$t $X/aln_$t*; }
run fs_s9.5ms10k_5000000 -s 9.5 --max-seqs 10000 -e 10 || exit 1
run fs_exh_5000000 --exhaustive-search 1 -e 10 || exit 1
rm -rf $X
