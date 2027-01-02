#!/bin/bash
# ATLAS step 2: string alignment (Foldseek, no coordinates) and TM-score ranking on the coarse traces for every finished chunk of step 1. usage: a2_rank.sh NAME THREADS; several may run; stops when all chunks are ranked
set -u; W=$1; T=$2; A=/home/noahh/frontier_testbed/atlas; M=/dev/shm/zerop_master/atlas; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; mkdir -p $A/rank $M/w$W; export CUDA_VISIBLE_DEVICES=
N=$(ls $A/chunks | wc -l); rmdir $A/rank/*.lock$W 2>/dev/null
while [ $(ls $A/rank/*.bin 2>/dev/null | wc -l) -lt $N ]; do f=0
  for d in $A/scan/*.done; do c=$(basename $d .done); [ -e $A/scan/$c.done ] && [ ! -s $A/rank/$c.bin ] && mkdir $A/rank/$c.lock 2>/dev/null || continue; f=1; t=$(date +%s); rm -f $M/w$W/*
    $FG createsubdb $A/chunks/$c $M/n $M/w$W/q --subdb-mode 1 -v 1; rm -f $M/w$W/q_ca*
    nice -n 10 $FG structurealign $M/w$W/q $M/pad $A/scan/$c $M/w$W/al -a -e inf --sort-by-structure-bits 0 --threads $T -v 2 && nice -n 10 $A/zatlas rank $M/ca $M/w$W/al $M/qmap.u32 $A/rank/$c.bin $T 0.4 > $A/rank/$c.json && rm -f $A/scan/$c
    echo -e "$c\t$(( $(date +%s) - t ))\t$(date -Is)" >> $A/rank/times.tsv; rmdir $A/rank/$c.lock; done
  [ $f = 0 ] && sleep 20; done
date -Is > $A/RANK_DONE
