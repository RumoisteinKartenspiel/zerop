#!/bin/bash
# Main rate-accuracy curve (codebooks fitted on all domains, unit/engine-native reconstruction).
T=$TESTBED
export TMPDIR=$T/tmp/alphabet OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $T/exp/alphabet
PY="nice -n 19 $T/venv/bin/python"
CBS="vq_20 vq_64 vq_256 vq_1024 vq_4096 pq_2x256 rvq_2x256 pq_4x256 rvq_4x256"
$PY run_curve.py all unit asym_r0,sym_r0 $CBS
$PY run_curve.py all unit asym_r1,sym_r1 $CBS
