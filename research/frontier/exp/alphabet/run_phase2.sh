#!/bin/bash
# Phase 2: aa-conditioned codebooks, cell-mean reconstruction, code-string rates.
T=$TESTBED
export TMPDIR=$T/tmp/alphabet OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $T/exp/alphabet
PY="nice -n 19 $T/venv/bin/python"
$PY fit_codebooks.py all vqaa_16 vqaa_64 vqaa_256
$PY run_curve.py all unit asym_r0,sym_r0 vqaa_16 vqaa_64 vqaa_256
$PY run_curve.py all mean asym_r0,sym_r0 vq_256 vq_4096
$PY rate.py all vq_20 vq_64 vq_256 vq_1024 vq_4096 pq_2x256 rvq_2x256 pq_4x256 rvq_4x256 vqaa_16 vqaa_64 vqaa_256
