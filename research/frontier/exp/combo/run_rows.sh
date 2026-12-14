#!/bin/bash
export TMPDIR=$TESTBED/tmp/combo OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $TESTBED/exp/combo
P=../../venv/bin/python
G="--vec3d --tm-fast1 --gate-enable --gate-mode sqrt_minl --gate-thresh"
$P run.py b_sph03_csls1k_g43 sph0.3 1000 $G 43.3
$P run.py c_sph03_aa0_csls1k_g43 sph0.3 1000 $G 43.3 --aa-weight 0
$P run.py d_sph03_csls2k_g43 sph0.3 2000 $G 43.3
$P run.py d_sph03_aa0_csls2k_g43 sph0.3 2000 $G 43.3 --aa-weight 0
$P run.py d_sph03_csls2k_g52 sph0.3 2000 $G 52
$P run.py d_sph03_aa0_csls2k_g52 sph0.3 2000 $G 52 --aa-weight 0
$P run.py e_sph045_aa0_csls1k_g43 sph0.45 1000 $G 43.3 --aa-weight 0
$P run.py a2_stock_csls2k_g43 stock 2000 $G 43.3
