#!/bin/bash
# usage: run_tm.sh DIR ; Foldseek TM-align (exact, tmalign-fast 0) on given pairs, CPU 16 threads
set -e; D=$1; cd $D
export TMPDIR=/dev/shm/zerop_master/tmp CUDA_VISIBLE_DEVICES=""
F=/home/noahh/programs/foldseek/bin/foldseek; S=/dev/shm/zerop_master/fs_scope/db; A=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50
FMT=query,target,qtmscore,ttmscore,alntmscore,evalue,bits,qlen,tlen
for x in scope:$S afdb:$A; do n=${x%%:*}; T=${x#*:}
  [ -s tm_$n.tsv ] && continue
  nice -n 10 $F tsv2db pref_$n.tsv pref_$n --output-dbtype 7 -v 1
  nice -n 10 $F tmalign $S $T pref_$n aln_$n --threads 16 --tmalign-fast 0 -a 1 -v 1
  nice -n 10 $F convertalis $S $T aln_$n tm_$n.tsv.tmp --format-output $FMT --threads 16 -v 1
  mv tm_$n.tsv.tmp tm_$n.tsv; rm -f pref_${n} pref_${n}.* pref_${n}_* aln_${n} aln_${n}.*
done
echo done $D
