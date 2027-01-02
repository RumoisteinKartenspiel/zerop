#!/bin/bash
# any code on SCOPe40: centroids, letters, profiles. usage: l18_codes.sh GPU CODE "w3 wa" ["w3 wa" ...]   (CODE: name in dev/l0)
cd "$(dirname "$0")"; L=/home/noahh/frontier_testbed/atlas/logs; D=/dev/shm/zerop_master/dev; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python; E=/home/noahh/frontier_testbed/env/bin/python; g=$1; n=$2; shift 2
[ -s $D/l0/$n.cent.npy ] || $E guarded_run.py $g $L/c_$n.log $PY -W ignore l8_encode.py $D/l0/$n.pt cent; $E guarded_run.py $g $L/c2_$n.log $PY -W ignore l17_s40.py $D/l0/$n.pt; tail -n 2 $L/c2_$n.log
for w in "$@"; do set -- $w; $E guarded_run.py $g $L/c3_$n.$1.$2.log $PY -W ignore l10_scale.py prof $D/l0/$n.pt $1 $2 $D/big/${n}_$1_$2.prof; done
