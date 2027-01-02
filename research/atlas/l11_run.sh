#!/bin/bash
# after the encoding: three profile settings, scans on borrowed GPUs, recall. usage: l11_run.sh CODE NAME GPU "w3 wa" ["w3 wa" ...]
cd "$(dirname "$0")"; L=/home/noahh/frontier_testbed/atlas/logs; D=/dev/shm/zerop_master/dev; B=$D/big; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python; E=/home/noahh/frontier_testbed/env/bin/python; n=$1; g=$2; shift 2
for w in "$@"; do set -- $w; t=${n}_$1_$2${WL:+_WL$WL}; $E guarded_run.py $g $L/prof_$t.log $PY -W ignore l10_scale.py prof $D/l0/$n.pt $1 $2 $B/$t.prof; $E guarded_run.py $g $L/scan_$t.log $D/lscan2 $B/$n.u8 $B/db.off $B/$t.prof 10000 $B/$t.out $([ "$w" = "0 0" ] || echo $B/pair.u16); done
