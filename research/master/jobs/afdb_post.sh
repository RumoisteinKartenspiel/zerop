#!/bin/bash
# TIMEOUT: 28800
# AFDB sample post-processing (after the stream job): compact zerop store + fp16 Stage-1 vectors, 3Di int8 vectors.
# Rerunnable: each step skips if its output exists.
set -e
D=/home/noahh/frontier_testbed/data/afdb50_sample; W=/home/noahh/frontier_testbed/zerop_master
T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; export TMPDIR=/dev/shm/zerop_master
grep -q "^DONE" $W/phase0/afdb/tarsample.log || { echo "stream not complete"; exit 1; }
mkdir -p $D/zc $D/vec
if [ ! -s $D/vec/afdb.t0f16 ]; then
  ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 $W/bin_fe/zerop_compact_v1 build $D/fsdb/afdb50 $T/tier0_proj.f32 $D/zc/afdb \
     --vec-out $D/vec/afdb.t0f16.tmp 2>&1 | grep -v "^build: [0-9]*/" ; mv $D/vec/afdb.t0f16.tmp $D/vec/afdb.t0f16
fi
if [ ! -s $D/vec/afdb.z3i8.npy ]; then
  [ -s /dev/shm/zerop_master/p1/z3model.npz ] || { echo "need z3model from p1a"; exit 1; }
  cp /dev/shm/zerop_master/p1/z3model.npz $W/phase1/z3model_dev.npz
  NPROC=24 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/noahh/frontier_testbed/env/bin/python $W/phase1/afdb_z3.py $D/fsdb/afdb50 $W/phase1/z3model_dev.npz $D/vec/afdb.z3i8.npy
fi
ls -la $D/vec $D/zc
[ -s $D/vec/clusters_v3.idx.npy ] || /home/noahh/frontier_testbed/env/bin/python $W/phase1/clusters_idx.py
