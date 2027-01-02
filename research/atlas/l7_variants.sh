#!/bin/bash
# variants of the residue code on borrowed GPUs 1-4 (each dies at a foreign login); the atlas scans of these GPUs are paused meanwhile and go on afterwards. usage: l7_variants.sh STEPS
cd "$(dirname "$0")"; L=/home/noahh/frontier_testbed/atlas/logs; D=/dev/shm/zerop_master/dev/l0; E=/home/noahh/frontier_testbed/env/bin/python; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python
until grep -q "AFDB pairs" $L/l6.log; do pgrep -f l6_run.sh > /dev/null || { echo "pairs failed"; exit 1; }; sleep 3; done
scan() { for p in $(pgrep -u noahh -x foldseek-gpu); do g=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'); [ "$g" = "$2" ] && grep -q ungappedprefilter /proc/$p/cmdline && kill -$1 $p; done; }
one() { scan STOP $1; $E guarded_run.py $1 $L/v_$2.log bash -c "$PY -W ignore l2_train.py $D/v_$2.pt $STEPS af $3 && $PY -W ignore l3_eval.py $D/v_$2.pt 200"; scan CONT $1; }
STEPS=$1; one 1 big "h=384 dim=48" & one 2 onlyaf "mix=1" & one 3 noaa "noaa" & one 4 no3di "no3di" & wait; echo done
