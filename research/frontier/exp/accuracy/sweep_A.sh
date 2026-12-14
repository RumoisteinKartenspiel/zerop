#!/bin/bash
# Idea 3: one-at-a-time engine parameter sweep on half-A subset queries (4 threads, nice 19).
export TMPDIR=$TESTBED/tmp/accuracy OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=../../venv/bin/python
run() { nice -n 19 $PY engine.py A "$1" "$2"; }
run stock ""
run cs45 "--cos-scale 45"; run cs65 "--cos-scale 65"
run sh-16 "--cos-shift -16"; run sh-24 "--cos-shift -24"
run go16 "--gap-open 16"; run go26 "--gap-open 26"
run ge1.6 "--gap-extend 1.6"; run ge2.6 "--gap-extend 2.6"
run aa0.7 "--aa-weight 0.7"; run aa2.1 "--aa-weight 2.1"; run aa0 "--aa-weight 0"
run cb0.5 "--comp-bias-scale 0.5"; run cb1.5 "--comp-bias-scale 1.5"
