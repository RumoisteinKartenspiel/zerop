#!/bin/bash
# Back-to-back timing: stock 0p (harness.search, 4 threads, rescore3d on/off) and Foldseek modes. Run from exp/baselines.
F=$FOLDSEEK_BIN
B=$TESTBED
export TMPDIR=$B/tmp/baselines OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
zp() { $B/venv/bin/python -c "
import sys; sys.path.insert(0,'$B/harness'); import frontier as H
t,s=H.search(H.STOCK_DB,'zp/stock_r3d$1_$2.tsv',queries='sub',threads=4,rescore3d=bool($1)); print('zerop_r3d$1 $2 wall_s',s)" | tee -a fs/timing.txt; }
fsrun() { N=$1; shift; rm -rf fs/tmp_$N; mkdir -p fs/tmp_$N
  s=$(date +%s.%N)
  nice -n 19 $F search fs/db/qsub fs/db/scope40 fs/aln_$N fs/tmp_$N --threads 4 --gpu 0 -e 10 --max-seqs 1000 -a 1 "$@" > fs/log_$N.txt 2>&1
  e=$(date +%s.%N)
  if [[ "$*" == *"alignment-type 1"* ]]; then COLS=query,target,alntmscore,qtmscore,ttmscore,bits,evalue; else COLS=query,target,bits,evalue,prob; fi
  nice -n 19 $F convertalis fs/db/qsub fs/db/scope40 fs/aln_$N fs/res_$N.m8 --threads 4 --format-output $COLS >> fs/log_$N.txt 2>&1
  e2=$(date +%s.%N)
  echo "foldseek_$N search_wall_s $(echo "$e - $s" | bc) convertalis_s $(echo "$e2 - $e" | bc)" | tee -a fs/timing.txt
  rm -rf fs/tmp_$N; }
mkdir -p zp; uptime >> fs/timing.txt
zp 1 a; zp 0 a
fsrun default
zp 1 b
fsrun exhaustive --exhaustive-search 1
zp 1 c
fsrun tm --alignment-type 1
zp 1 d; zp 0 d
uptime >> fs/timing.txt
