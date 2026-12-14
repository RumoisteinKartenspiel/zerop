#!/bin/bash
# Our earlier lossless compact store (zerop_compact build) on the SCOPe40 set; prints B/res by component.
B=$TESTBED; cd $B/exp/baselines
export TMPDIR=$B/tmp/baselines OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p compact/tables
[ -f compact/tables/null_moments.f64 ] || $B/venv/bin/python $B/zerop/scripts/export_compact_tables.py compact/tables
export ZC_NULL_TABLE=$PWD/compact/tables/null_moments.f64
/usr/bin/time -f "wall %e s" $B/zerop/bin/zerop_compact build $B/data/prep/set.coords.bin compact/tables/tier0_proj.f32 compact/scope40 --seg $B/data/prep/set.seg.bin
ls -l compact/
