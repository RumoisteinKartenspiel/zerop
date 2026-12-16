# TIMEOUT: 18000
# Foldseek exhaustive rerun with the protocol setting -e inf (PROTOCOLS A: --exhaustive-search 1 -e inf). The hold-out B,
# 5 M and 7.5 M baselines had used -e 10 (found by the independent verifier 06:30): e-value cut lists short (22 of 300
# queries < 1000 hits at 7.5 M), which flattered our P@1000. Order: B (0.5 M), 7.5 M, 5 M. Lists -> fs_fixed/fs_exhinf_*.tsv,
# timing recorded (16 threads).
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
O2=$W/phase8/fs_einf; mkdir -p $O2
run2() { local t=$1 q=$2 m=$3; shift 3; [ -s $F/$t.tsv ] && return 0; local XX=$W/scratch/einf_$t; rm -rf $XX; mkdir -p $XX
  local t0=$(date +%s.%N); $FS search $q $m $XX/aln $XX/tmp --threads 16 -a "$@" > $O2/$t.log 2>&1 || return 1; local t1=$(date +%s.%N)
  $FS convertalis $q $m $XX/aln $XX/$t.tsv --format-output query,target,bits,alntmscore --threads 16 >> $O2/$t.log 2>&1 || return 1
  echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"$*\"}" > $O2/$t.time.json
  mv $XX/$t.tsv $F/$t.tsv.tmp && mv $F/$t.tsv.tmp $F/$t.tsv; rm -rf $XX; }
MD=/dev/shm/zerop_master/p1hb
run2 fs_exhinf_B $MD/fq $W/scratch/fsg_500000/m --exhaustive-search 1 -e inf || exit 1
cp $F/fs_exhinf_B.tsv $MD/fs/fs_exhinf_B.tsv
run2 fs_exhinf_all $S/q $S/m_all --exhaustive-search 1 -e inf || exit 1
run2 fs_exhinf_5000000 $S/q $M --exhaustive-search 1 -e inf || exit 1
rm -rf $X
exit 0
