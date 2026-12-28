#!/bin/bash
# TIMEOUT: 100000
# NOSTEAL
# E38 (2026-12-28, STATUS "Planned" 4): why does one vector per chain miss neighbours? Whole-chain vectors against structural-domain vectors and equal-length pieces (control) in the shortlist, 7.5 M, set A. Then the share of the
# 100 closest entries (exact TM-align truth of E4) in the first 1,000 to 50,000 candidates, next to the string scan (gp20k).
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh; O=$W/e_review/nm/e38; G=$W/scratch/e38; mkdir -p $O $G; export CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=16; rm -f $O/notes.txt
gpu_wait_free 6 1440 >> $O/gpu.log || exit 1
[ -s $O/run.json ] || nice -n 19 $P e38_domvec.py $G $O > $O/run.log 2>&1 || { echo "vectors failed" >> $O/notes.txt; exit 1; }
rm -rf $G; export CUDA_VISIBLE_DEVICES=""; nice -n 19 $P e4c_ceiling.py $O/ceiling.json $O/dump_chain.npz $O/dump_domains.npz $O/dump_equal.npz "contam/dump50k.sum0.5+csls@all.npz" contam/dump50k.gp20k@all.npz > $O/ceiling.log 2>&1 || { echo "ceiling failed" >> $O/notes.txt; exit 1; }
cat $O/ceiling.log; date -u +%FT%TZ > $O/E38_DONE
