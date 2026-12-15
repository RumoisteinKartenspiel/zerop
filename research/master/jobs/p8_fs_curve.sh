# TIMEOUT: 21600
# recall-vs-time curve for Foldseek (paper figure): same 300 TEST queries, 16 threads, at 0.5 M and 7.5 M:
# -s 4, -s 9.5, -s 9.5 --max-seqs 10000 (default -s 7.5 and exhaustive already measured). Load recorded per run.
while [ -e /dev/shm/zerop_master/TIMED_CPU ]; do sleep 30; done
export TMPDIR=/dev/shm/zerop_master/tmp
FS=/home/noahh/programs/foldseek/bin/foldseek; P=/home/noahh/frontier_testbed/env/bin/python; A=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50; Q=/dev/shm/zerop_master/fs_scope/db
W=/home/noahh/frontier_testbed/zerop_master/phase8; O=$W/fs_scale; S=/dev/shm/zerop_master/fs_scale
sub=$S/a_500000; M5=$S/m_500000
for e in "" _ss _ca _h; do [ -s $M5$e.dbtype ] || [ -s $sub$e.dbtype ] || $FS createsubdb $S/afdb_500000.keys $A$e $sub$e --subdb-mode 1 >> $O/prep_curve.log 2>&1 || exit 1; done
for e in "" _ss _ca _h; do [ -s $M5$e.dbtype ] || $FS concatdbs $Q$e $sub$e $M5$e --threads 16 >> $O/prep_curve.log 2>&1 || exit 1; done
rm -f $sub $sub.* ${sub}_*
run() {  # run TAG DB ARGS...
  local t=$1 M=$2; shift 2; [ -s $O/$t.json ] && return 0
  local t0=$(date +%s.%N); $FS search $S/q $M $S/aln_$t $S/tmp_$t --threads 16 -a "$@" > $O/$t.log 2>&1 || return 1; local t1=$(date +%s.%N)
  $FS convertalis $S/q $M $S/aln_$t $S/$t.tsv --format-output query,target,bits,alntmscore --threads 16 >> $O/$t.log 2>&1 || return 1
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$*\"}" > $O/$t.time.json
  $P $W/fs_scale_eval.py $S/$t.tsv $S/queries.names $O/$t.json.tmp && mv $O/$t.json.tmp $O/$t.json
  rm -rf $S/tmp_$t $S/aln_$t*
}
for n in 500000 all; do M=$S/m_$n
  run fs_s4_$n $M -s 4 || exit 1
  run fs_s9.5_$n $M -s 9.5 || exit 1
  run fs_s9.5ms10k_$n $M -s 9.5 --max-seqs 10000 -e 10 || exit 1
done
