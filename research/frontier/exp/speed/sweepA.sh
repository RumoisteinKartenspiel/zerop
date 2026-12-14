#!/bin/bash
# Part A sweep: stock engine options, 2,000-query subset, 3 threads (relative timing), plus 1 vs 4 thread profiles.
export TMPDIR=$TESTBED/tmp/speed OPENBLAS_NUM_THREADS=1
cd $TESTBED/exp/speed
P="nice -n 19 ../../venv/bin/python runA.py"
$P prof_r3d1_t4 prof 4 1
$P s_r3d1 stock 3 1
$P s_r3d0 stock 3 0
$P s_r3d1_k300 stock 3 1 --topk 300
$P s_r3d1_k100 stock 3 1 --topk 100
$P s_r3d0_k300 stock 3 0 --topk 300
$P s_r3d0_k100 stock 3 0 --topk 100
$P s_r3d1_tmfast1 stock 3 1 --tm-fast1
$P s_r3d1_vec3d stock 3 1 --vec3d
$P s_r3d1_vec3d_tmfast1 stock 3 1 --vec3d --tm-fast1
for g in "sqrt_minl 17.6" "sqrt_minl 28.9" "sqrt_minl 43.3" "sqrt_minl 61.8" "raw 335" "sqrt_lq 26.9" "ka_log 304"; do
  set -- $g
  $P s_r3d1_gate_${1}_$2 stock 3 1 --gate-enable --gate-mode $1 --gate-thresh $2
done
for g in "sqrt_minl 17.6" "sqrt_minl 28.9" "sqrt_minl 43.3"; do
  set -- $g
  $P s_r3d1_gate_${1}_${2}_skiprev stock 3 1 --gate-enable --gate-mode $1 --gate-thresh $2 --skip-rev-early
done
$P s_r3d1_isa_avx2 stock 3 1 --isa avx2
$P s_r3d1_isa_vnni stock 3 1 --isa vnni256 || echo "vnni256 failed"
$P prof_r3d0_t1 prof 1 0
$P prof_r3d1_t1 prof 1 1
