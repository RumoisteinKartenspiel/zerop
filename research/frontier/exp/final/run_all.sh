#!/bin/bash
# confirmation on all 11,211 queries (sequential, 4 threads)
export TMPDIR=$TESTBED/tmp/final OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $TESTBED/exp/final
P=../../venv/bin/python
G="--vec3d --tm-fast1 --gate-enable --gate-mode sqrt_minl --gate-thresh 43.3"
$P build_db.py sph0.3 all > build_sph0.3_all.log 2>&1 && $P stage1.py sph0.3 all > stage1_sph0.3_all.log 2>&1
$P build_db.py sph0.45 all > build_sph0.45_all.log 2>&1 && $P stage1.py sph0.45 all > stage1_sph0.45_all.log 2>&1
QSET=all $P run.py all_r6_stock stock stock 1000
QSET=all $P run.py all_r3b_sph03_two_K1000 sph0.3_all cands_two_M3000_K1000.tsv 1000 $G
QSET=all $P run.py all_r5_sph045_two_K1000_aa0 sph0.45_all cands_two_M3000_K1000.tsv 1000 $G --aa-weight 0
echo ALLDONE
