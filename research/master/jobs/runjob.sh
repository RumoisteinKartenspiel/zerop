#!/bin/bash
# runjob.sh RECDIR TAG ENGINE QUERIES [run.py args...]: skip if RECDIR/TAG.json exists (rerunnable queue job)
R=$1; T=$2; shift 2
if [ -s "$R/$T.json" ]; then echo "skip $T (record exists)"; exit 0; fi
exec /home/noahh/frontier_testbed/env/bin/python /home/noahh/frontier_testbed/zerop_master/bin/run.py "$R" "$T" "$@"
