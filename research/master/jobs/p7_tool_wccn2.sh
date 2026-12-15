#!/bin/bash
# TIMEOUT: 5400
# phase 7: tool with --metric wccn (DEV-fitted); final-z3 inside the engine (v6 --final-z3-vecs, original z3 vectors).
# SCOPe40 all-vs-all, 3 modes, GPU timing via --timing-json (+ wall time).
export TMPDIR=/dev/shm/zerop_master/tmp; mkdir -p $TMPDIR
P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase7; D=/dev/shm/zerop_master/fe_scope_db_wccn
[ -s $D/build.json ] || $P /home/noahh/zerop/scripts/zerop_fe.py build /dev/shm/zerop_master/fs_scope/db $D --metric wccn || exit 1
for m in fast default sensitive; do
  [ -s $O/toolw2_$m.eval.txt ] && continue
  /usr/bin/time -v -o $O/toolw2_$m.time.txt $P /home/noahh/zerop/scripts/zerop_fe.py search /dev/shm/zerop_master/fs_scope/db $D /dev/shm/zerop_master/runs/toolw2_$m.tsv --mode $m --timing-json $O/toolw2_$m.timing.json > $O/toolw2_$m.log 2>&1 || exit 1
  for s in all test dev; do echo "$s $($P $W/bin/zeval.py /dev/shm/zerop_master/runs/toolw2_$m.tsv $s | head -1)"; done > $O/toolw2_$m.eval.txt.tmp && mv $O/toolw2_$m.eval.txt.tmp $O/toolw2_$m.eval.txt
done
