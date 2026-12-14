#!/bin/bash
# compressca on a COPY of the stock DB, then search the subset with the .ca_d16 only (float .ca removed from the copy)
# and compare to the stock hits produced by the same engine/flags.
B=$TESTBED; cd $B/exp/baselines
export TMPDIR=$B/tmp/baselines OMP_NUM_THREADS=4
[ -f d16/scope40.ca_d16 ] || { cp $B/data/prep/db/scope40.* d16/; nice -n 19 $B/zerop/bin/sw_fast_0p_mmap compressca d16/scope40 --verify; }
rm -f d16/scope40.ca
$B/venv/bin/python -c "
import sys; sys.path.insert(0,'$B/harness'); import frontier as H
t,s=H.search('d16/scope40','d16/hits_d16_r3d1.tsv',queries='sub',threads=4,rescore3d=True); print('d16 r3d1 wall_s',s); print(H.short(H.evaluate_tsv(t)))"
cmp d16/hits_d16_r3d1.tsv zp/stock_r3d1_a.tsv && echo IDENTICAL_TO_STOCK_r3d1
