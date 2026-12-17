#!/bin/bash
# TIMEOUT: 172800
# X4: wait for the X1 SCOPe (GPU 6) and 7.5 M (GPU 7) jobs, then rebuild SUMMARY.md (e_summary -> s_summary -> v2_summary ->
# x_summary "1 B projection"). Named *aggregate* so it still runs in the final hours before the compute deadline.
W=/home/noahh/frontier_testbed/zerop_master; P=/home/noahh/frontier_testbed/env/bin/python; O=$W/e_review/x1
i=0; while [ $i -lt 2800 ] && ! { [ -s $O/SCOPE_DONE ] && [ -s $O/AFDB_DONE ]; }; do sleep 60; i=$((i+1)); done
cd $W/phase1; nice -n 19 $P e_aggregate.py > $O/aggregate.log 2>&1; nice -n 19 $P e_summary.py >> $O/aggregate.log 2>&1 || exit 1
date -u +%FT%TZ > $O/AGG_DONE; exit 0
