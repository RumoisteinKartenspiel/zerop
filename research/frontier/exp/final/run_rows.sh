#!/bin/bash
# all engine rows (sequential, 4 threads each)
export TMPDIR=$TESTBED/tmp/final OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $TESTBED/exp/final
P=../../venv/bin/python
G="--vec3d --tm-fast1 --gate-enable --gate-mode sqrt_minl --gate-thresh 43.3"
$P stage1.py sph0.45 > stage1_sph0.45.log 2>&1
# r1_sph03_itq256 was run first by hand with the same command as below
$P run.py r2_sph03_itq511 sph0.3 cands_itq511_csls_K1000.tsv 1000 $G
$P run.py r3_sph03_two_K300 sph0.3 cands_two_M3000_K300.tsv 300 $G
$P run.py r3_sph03_two_K1000 sph0.3 cands_two_M3000_K1000.tsv 1000 $G
$P run.py r4_sph03_itq256_aa0 sph0.3 cands_itq256_csls_K1000.tsv 1000 $G --aa-weight 0
NOCB=1 $P run.py r4_sph03_itq256_aa0_nocb sph0.3 cands_itq256_csls_K1000.tsv 1000 $G --aa-weight 0
$P run.py r4_sph03_itq511_aa0 sph0.3 cands_itq511_csls_K1000.tsv 1000 $G --aa-weight 0
$P run.py r4_sph03_two_K300_aa0 sph0.3 cands_two_M3000_K300.tsv 300 $G --aa-weight 0
$P run.py r4_sph03_two_K1000_aa0 sph0.3 cands_two_M3000_K1000.tsv 1000 $G --aa-weight 0
$P run.py r5_sph045_two_K1000 sph0.45 cands_two_M3000_K1000.tsv 1000 $G
$P run.py r5_sph045_two_K1000_aa0 sph0.45 cands_two_M3000_K1000.tsv 1000 $G --aa-weight 0
$P run.py r5_sph045_two_K300 sph0.45 cands_two_M3000_K300.tsv 300 $G
$P run.py r6_stock stock stock 1000
