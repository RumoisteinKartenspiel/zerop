# TIMEOUT: 21600
# Foldseek recall-vs-time points at the nested 5 M subset (completes the 0.5 M / 7.5 M curves): -s 4, max-seqs 10k / 100k
# (-e 10), exhaustive (-e 10); 16 threads, load recorded. The 5 M Foldseek DB is built on disk (work directory) because
# the RAM disk is near its limit; removed afterwards.
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; P=/home/noahh/frontier_testbed/env/bin/python; A=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50; Q=/dev/shm/zerop_master/fs_scope/db
W=/home/noahh/frontier_testbed/zerop_master/phase8; O=$W/fs_scale; S=/dev/shm/zerop_master/fs_scale; X=/home/noahh/frontier_testbed/zerop_master/scratch/fs5M; mkdir -p $X
sub=$X/a_5000000; M=$X/m_5000000
for e in "" _ss _ca _h; do [ -s $M$e.dbtype ] || [ -s $sub$e.dbtype ] || $FS createsubdb $S/afdb_5000000.keys $A$e $sub$e --subdb-mode 1 >> $O/prep_curve5M.log 2>&1 || exit 1; done
for e in "" _ss _ca _h; do [ -s $M$e.dbtype ] || $FS concatdbs $Q$e $sub$e $M$e --threads 16 >> $O/prep_curve5M.log 2>&1 || exit 1; done
rm -f $sub $sub.* ${sub}_*
run() {  # run TAG ARGS...
  local t=$1; shift; [ -s $O/$t.json ] && return 0
  local t0=$(date +%s.%N); $FS search $S/q $M $X/aln_$t $X/tmp_$t --threads 16 -a "$@" > $O/$t.log 2>&1 || return 1; local t1=$(date +%s.%N)
  $FS convertalis $S/q $M $X/aln_$t $X/$t.tsv --format-output query,target,bits,alntmscore --threads 16 >> $O/$t.log 2>&1 || return 1
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$*\"}" > $O/$t.time.json
  $P $W/fs_scale_eval.py $X/$t.tsv $S/queries.names $O/$t.json.tmp && mv $O/$t.json.tmp $O/$t.json
  rm -rf $X/tmp_$t $X/aln_$t* $X/$t.tsv
}
run fs_s4_5000000 -s 4 || exit 1
run fs_s9.5ms10k_5000000 -s 9.5 --max-seqs 10000 -e 10 || exit 1
run fs_s9.5ms100k_5000000 -s 9.5 --max-seqs 100000 -e 10 || exit 1

run fs_exh_5000000 --exhaustive-search 1 -e 10 || exit 1
rm -rf $X
